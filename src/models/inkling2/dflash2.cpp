// src/models/inkling2/dflash2.cpp - Inkling 2's embedded DFlash 2 block-diffusion drafter (see dflash2.hpp).
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#if !defined(BASALT_HIP)
#include "basalt/prefill/fp4_dense.hpp"
#endif
#include "basalt/log.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/tp2_comm.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
#if !defined(BASALT_HIP)
namespace bp = basalt::prefill;
#endif

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kE = kWidth;
constexpr int kSlice = 8;
constexpr int kSoloCommitMax = 32;
constexpr int kRingExtra = 64;
constexpr int kFp4Mats = 9;   // q, k, v, o, gate, up, down, conv_a, conv_f

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

void ws_need(const Dflash2Geometry& d, int n_vocab, bool head_fp4, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    partial = tickets = 0;
    const auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(wg::Format::Q8, kDf2Targets * kE, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Q8, kE, {kDf2Dyn}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2Q, kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kDf2Q, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(wg::Format::Nvfp4, d.n_ff, {kE}, wg::Epilogue::Store);
    need(head_fp4 ? wg::Format::Nvfp4 : wg::Format::Q8, kE, {n_vocab}, wg::Epilogue::Store);
    need(wg::Format::Bf16, kE, {kDf2Rank}, wg::Epilogue::Store);
#if defined(BASALT_HIP)
    // conv_gemm_pack_kernel uses [9][4][6][32][16] partial floats and 9 tickets.
    partial = std::max<size_t>(partial, (size_t) 9 * 4 * 6 * 32 * 16);
    tickets = std::max<size_t>(tickets, 9);
#endif
}

void window_range(const Dflash2Geometry& d, int64_t pos, int64_t lo, int64_t& win, bool& block_win) {
    if (lo <= 0 || pos - lo >= (int64_t) d.window - 1) {
        win = d.window;
        block_win = false;
    } else {
        win = std::max<int64_t>(1, pos - lo + 1);
        block_win = true;
    }
}

int df2_attn_splits() {
    static const int v = []() {
        if (const char* e = std::getenv("BASALT_DF2_ATTN_SPLITS")) {
            char* end = nullptr;
            const long x = std::strtol(e, &end, 10);
            if (end != e && x >= 0 && x <= 64) return (int) x;
        }
#if defined(BASALT_HIP)
        return 16;
#else
        return 0;
#endif
    }();
    return v;
}

#if defined(BASALT_HIP)
bool df2_tp2_head_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_DF2_TP2_HEAD");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool df2_conv_fp4_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_DF2_CONV_FP4");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool df2_sys_wb_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_DSPARK_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        if (const char* e = std::getenv("BASALT_TP2_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        return false;
    }();
    return v;
}

bool df2_graphs_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_DF2_GRAPHS");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool df2_tp2_layers_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_DF2_TP2_LAYERS");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}
#endif

}  // namespace

// ---- weights ----------------------------------------------------------------------------------------------------------

Dflash2Weights::~Dflash2Weights() {
#if defined(BASALT_HIP)
    for (void* p : unc_allocs_) tp2_free_dev(p);
    if (peer_dev_ >= 0 && (!peer_allocs_.empty() || !peer_unc_allocs_.empty())) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_);
        for (void* p : peer_allocs_) (void) cudaFree(p);
        for (void* p : peer_unc_allocs_) tp2_free_dev(p);
        (void) cudaSetDevice(prev);
    }
#endif
    for (void* p : allocs_) (void) cudaFree(p);
}

void* Dflash2Weights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out) {
    out.reset();
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: dflash2 drafter: " + e}; };

    if (d.n_layers < 1 || d.n_layers > kDf2MaxLayers || d.block != kDf2Block || d.n_head != kDf2Heads ||
        d.n_head_kv != kDf2KvHeads || d.head_dim != kDf2HeadDim || d.conv_kernel != 2 || d.conv_group != kDf2ConvGroup ||
        d.selector_rank != kDf2Rank || d.selector_top_k != kDf2TopK || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        d.mask_id < 0 || d.mask_id >= g.n_vocab || (int) d.targets.size() != kDf2Targets || g.n_embd != kE) {
        return fail("a DFlash 2 layout this engine does not run (width 2304, 1..8 layers of 32 query and 8 KV heads of 128, "
                    "block 8, 2-tap group-16 convs, rank-256 top-16 selector, 4 target features)");
    }
    for (int k = 0; k + 1 < kDf2Targets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size())
        return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<Dflash2Weights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->target_eps = g.rms_eps;
    bool ok = true;
    std::string err;

    auto load = [&](const std::string& name, int type, uint64_t want_bytes) -> void* {
        if (!ok) return nullptr;
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != want_bytes) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return nullptr;
        }
        void* p = w->dev(want_bytes, ok);
        if (!ok) {
            err = "out of device memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = device;
        it.conv = core::Conv::Copy;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, kTypeF32, n * 4); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, kTypeBF16, n * 2); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) {
        return load(name, kTypeQ8_0, q8_bytes(rows, n_in));
    };

    w->fc_q8 = q8("dflash2.fc.weight", kE, (uint64_t) kDf2Targets * kE);
    w->fc_p = w->dev(q8_bytes(kE, (uint64_t) kDf2Targets * kE), ok);
    w->hidden_norm = f32("dflash2.hidden_norm.weight", kE);
    w->norm = f32("dflash2.norm.weight", kE);
    w->sel_h = bf16("dflash2.selector.hidden.weight", (uint64_t) kDf2Rank * kE);
    w->pred = bf16("dflash2.selector.pred", (uint64_t) g.n_vocab * kDf2Rank);
    w->succ = bf16("dflash2.selector.succ", (uint64_t) g.n_vocab * kDf2Rank);
    w->mask = (float*) w->dev((size_t) kE * 4, ok);

    w->layer.assign((size_t) d.n_layers, Dflash2Layer{});
    for (int l = 0; l < d.n_layers; ++l) {
        Dflash2Layer& L = w->layer[(size_t) l];
        const std::string b = "dflash2.blk." + std::to_string(l) + ".";
        L.wq = q8(b + "attn_q.weight", kDf2Q, kE);
        L.wk_q8 = q8(b + "attn_k.weight", kDf2KV, kE);
        L.wv_q8 = q8(b + "attn_v.weight", kDf2KV, kE);
        L.wk = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wv = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wo = q8(b + "attn_output.weight", kE, kDf2Q);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.conv_a = q8(b + "attn_conv.weight", kDf2Dyn, kE);
        L.conv_f = q8(b + "ffn_conv.weight", kDf2Dyn, kE);
        L.base_a = f32(b + "attn_conv.base", 4 * kE);
        L.base_f = f32(b + "ffn_conv.base", 4 * kE);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kDf2HeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kDf2HeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }

    w->head_fp4_rows = ((g.n_vocab + 127) / 128) * 128;
    w->head_fp4 = w->dev(bk::nvfp4p::bytes(w->head_fp4_rows, kE), ok);
    w->head_fp4_scale = (float*) w->dev(4, ok);
    if (!ok) return fail(err.empty() ? "out of device memory" : err);

    basalt::log::info("basalt inkling2",
                      "drafter: DFlash 2, %d non-causal sliding-window layers (window %d) reading target visits %d, %d, %d, "
                      "%.2f GiB on the GPU (NVFP4 block/head/KV planes, Q8 convs & fc, rank-%d selector)",
                      d.n_layers, d.window, d.targets[0], d.targets[1], d.targets[2],
                      (double) w->bytes() / (double) (1ull << 30), d.selector_rank);
    out = std::move(w);
    return {};
}

model::Result Dflash2Weights::finish(const void* head_q8, const uint16_t* emb, const float* en, float teps, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_norm = en;
    target_eps = teps;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    try {
        dflash2_make_mask(emb, geo.mask_id, en, target_eps, mask, s);
        const uint64_t ff = (uint64_t) geo.n_ff;
        const size_t tmp_bytes = std::max<size_t>({q8_bytes(kE, (uint64_t) kDf2Targets * kE),
                                                   q8_bytes(ff, kE),
                                                   q8_bytes(kDf2Q, kE)});
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, tmp_bytes) != cudaSuccess)
            throw std::runtime_error("out of device memory converting DFlash 2 planes");

        // fc_p gets Q8 planes [2304][9216] for Tensor Core wgemm; fc_q8 becomes 4 [2304][2304] Q8_0 slices for prompt MMQ.
        bk::wgemm::q8_planes(fc_q8, kE, (int64_t) kDf2Targets * kE, fc_p, s);
        cudaMemcpyAsync(tmp, fc_q8, q8_bytes(kE, (uint64_t) kDf2Targets * kE), cudaMemcpyDeviceToDevice, s);
        dflash2_split_fc_q8(tmp, fc_q8, s);

        if (head_fp4) bk::nvfp4p::from_q8(head_q8, head_fp4_rows, kE, head_fp4, head_fp4_scale, s, n_vocab);

#if defined(BASALT_HIP)
        conv_fp4 = df2_conv_fp4_enabled();
        constexpr int64_t kConvPadRows = ((kDf2Dyn + 127) / 128) * 128;   // 640
#else
        conv_fp4 = false;
#endif
        for (Dflash2Layer& L : layer) {
            bk::nvfp4p::from_q8(L.wk_q8, kDf2KV, kE, L.wk, L.fp4_scale + 1, s);
            bk::nvfp4p::from_q8(L.wv_q8, kDf2KV, kE, L.wv, L.fp4_scale + 2, s);

#if defined(BASALT_HIP)
            if (conv_fp4) {
                cudaMemcpyAsync(tmp, L.conv_a, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s);
                bk::nvfp4p::from_q8(tmp, kConvPadRows, kE, L.conv_a, L.fp4_scale + 7, s, kDf2Dyn);
                cudaMemcpyAsync(tmp, L.conv_f, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s);
                bk::nvfp4p::from_q8(tmp, kConvPadRows, kE, L.conv_f, L.fp4_scale + 8, s, kDf2Dyn);
            } else
#endif
            {
                cudaMemcpyAsync(tmp, L.conv_a, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s);
                bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_a, s);
                cudaMemcpyAsync(tmp, L.conv_f, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s);
                bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_f, s);
            }

            const struct {
                void* w;
                uint64_t rows, K;
                int sc_idx;
            } fp4[5] = {{L.wq, kDf2Q, kE, 0}, {L.wo, kE, kDf2Q, 3}, {L.gate, ff, kE, 4}, {L.up, ff, kE, 5}, {L.down, kE, ff, 6}};
            for (const auto& m : fp4) {
                cudaMemcpyAsync(tmp, m.w, q8_bytes(m.rows, m.K), cudaMemcpyDeviceToDevice, s);
                bk::nvfp4p::from_q8(tmp, (int64_t) m.rows, (int64_t) m.K, m.w, L.fp4_scale + m.sc_idx, s);
            }
        }
        const cudaError_t e = cudaStreamSynchronize(s);
        cudaFree(tmp);
        if (e != cudaSuccess) throw std::runtime_error("converting DFlash 2 planes failed");
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    finished_ = true;
    return {};
}

#if defined(BASALT_HIP)
model::Result Dflash2Weights::init_peer(int dev0, int dev1) {
    if (!finished_ || !head_fp4 || !df2_tp2_head_enabled() || peer_ready() || dev1 < 0 || dev1 == dev0) return {};
    constexpr int kTopChunk = 4096;
    const int total_chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    if (total_chunks < 2) return {};
    const int chunks0 = (total_chunks + 1) / 2;
    const int split = chunks0 * kTopChunk;   // divisible by both 4096 and 128
    const int vocab1 = n_vocab - split;
    const int rows1 = head_fp4_rows - split;
    if (split <= 0 || vocab1 <= 0 || rows1 <= 0 || split % 128 != 0 || rows1 % 128 != 0) return {};

    int prev = 0;
    (void) cudaGetDevice(&prev);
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

    namespace wg = bk::wgemm;
    constexpr int kQ2 = kDf2Q / 2;
    constexpr int kKv2 = kDf2KV / 2;
    const int ff2 = geo.n_ff / 2;
    constexpr int64_t kConvPadRows = ((kDf2Dyn + 127) / 128) * 128;
    const int64_t cells = ring_cells(geo);
    bool want_tp2_layers = df2_tp2_layers_enabled() && bk::nvfp4p::fits(ff2, kE) && bk::nvfp4p::fits(kE, ff2) &&
                           bk::nvfp4p::fits(kE, kQ2) && (kQ2 % 128 == 0) && (kKv2 % 128 == 0);

    if (want_tp2_layers) {
        const size_t wo_b = bk::nvfp4p::bytes(kE, kQ2);
        const size_t dn_b = bk::nvfp4p::bytes(kE, ff2);
        const size_t conv_b = conv_fp4 ? bk::nvfp4p::bytes(kConvPadRows, kE) : q8_bytes(kDf2Dyn, kE);
        const size_t head_b1 = bk::nvfp4p::bytes(rows1, kE) + (size_t) Dflash2Batch::kMaxHeadRows * kE * 2 * 2 +
                               (size_t) Dflash2Batch::kMaxHeadRows * (size_t) rows1 * 4;
        const size_t layer_b1 =
            layer.size() * (bk::nvfp4p::bytes(kQ2, kE) + 2 * bk::nvfp4p::bytes(kKv2, kE) + wo_b +
                            2 * bk::nvfp4p::bytes(ff2, kE) + dn_b + 2 * conv_b + 128 * 1024) +
            bk::gqa_decode_scratch_floats(cells, kDf2Block, kDf2Heads / 2, kDf2HeadDim) * 4 + (32ull << 20);
        const size_t layer_b0 = layer.size() * (wo_b + dn_b) + std::max(wo_b, dn_b) + (32ull << 20);
        constexpr size_t kReserve = 256ull << 20;
        size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
        bool room_ok = (cudaSetDevice(dev0) == cudaSuccess && cudaMemGetInfo(&free0, &total0) == cudaSuccess &&
                        cudaSetDevice(dev1) == cudaSuccess && cudaMemGetInfo(&free1, &total1) == cudaSuccess);
        (void) cudaGetLastError();
        (void) cudaSetDevice(prev);
        if (room_ok && (free0 < layer_b0 + kReserve || free1 < head_b1 + layer_b1 + kReserve)) {
            basalt::log::info("basalt inkling2",
                              "dflash2: insufficient free VRAM for TP2 5-layer shards (dev%d=%.0f MiB, dev%d=%.0f MiB); "
                              "falling back to TP2 head-only",
                              dev0, (double) free0 / (1ull << 20), dev1, (double) free1 / (1ull << 20));
            want_tp2_layers = false;
        }
    }

    std::vector<void*> p_allocs, p_unc, d0_allocs;
    std::vector<void*> d0_wo_tp2, d0_down_tp2;
    std::vector<Dflash2Layer> p_layers;
    float *pmask = nullptr, *penorm = nullptr, *pnorm = nullptr;
    PeerScratch pscr_layers{};
    void *ph = nullptr, *pact_u = nullptr, *pact_c = nullptr;
    float *psc = nullptr, *plogits = nullptr, *pws_p = nullptr;
    int32_t* pws_t = nullptr;
    size_t pf = 0, tk = 0;
    bool ok = false;

    for (int attempt = 0; attempt < 2; ++attempt) {
        p_allocs.clear();
        p_unc.clear();
        d0_allocs.clear();
        d0_wo_tp2.clear();
        d0_down_tp2.clear();
        p_layers.clear();
        pmask = penorm = pnorm = nullptr;
        pscr_layers = PeerScratch{};
        ph = pact_u = pact_c = nullptr;
        psc = plogits = pws_p = nullptr;
        pws_t = nullptr;
        pf = tk = 0;

        wg::Call hc;
        hc.fmt = wg::Format::Nvfp4;
        hc.K = kE;
        hc.n = 1;
        hc.m[0].rows = rows1;
        wg::workspace_need(hc, pf, tk);
        const size_t peer_head_groups = ((size_t) Dflash2Batch::kMaxHeadRows + wg::kRows - 1) / wg::kRows;
        pf *= peer_head_groups;
        tk *= peer_head_groups;
        if (want_tp2_layers) {
            auto need_l = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
                wg::Call c;
                c.fmt = fmt;
                c.K = K;
                c.epi = epi;
                c.n = 0;
                for (int64_t r : rows) c.m[c.n++].rows = r;
                size_t p = 0, t = 0;
                wg::workspace_need(c, p, t);
                pf = std::max(pf, p);
                tk = std::max(tk, t);
            };
            need_l(wg::Format::Q8, kE, {kDf2Dyn}, wg::Epilogue::Store);
            need_l(wg::Format::Nvfp4, kE, {kQ2, kKv2, kKv2}, wg::Epilogue::Store);
            need_l(wg::Format::Nvfp4, kQ2, {kE}, wg::Epilogue::Store);
            need_l(wg::Format::Nvfp4, kE, {ff2, ff2}, wg::Epilogue::SwiGLU);
            need_l(wg::Format::Nvfp4, ff2, {kE}, wg::Epilogue::Store);
            pf = std::max<size_t>(pf, (size_t) 9 * 4 * 6 * 32 * 16);
            tk = std::max<size_t>(tk, 9);
        }

        void* tmp_hi = nullptr;
        ok = true;
        if (want_tp2_layers) {
            if (cudaSetDevice(dev0) != cudaSuccess) {
                ok = false;
            } else {
                auto d0_alloc = [&](size_t bytes) -> void* {
                    void* p = nullptr;
                    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
                        ok = false;
                        return nullptr;
                    }
                    d0_allocs.push_back(p);
                    return p;
                };
                const size_t wo_b = bk::nvfp4p::bytes(kE, kQ2);
                const size_t dn_b = bk::nvfp4p::bytes(kE, ff2);
                if (cudaMalloc(&tmp_hi, std::max(wo_b, dn_b)) != cudaSuccess) ok = false;
                d0_wo_tp2.resize(layer.size(), nullptr);
                d0_down_tp2.resize(layer.size(), nullptr);
                for (size_t l = 0; ok && l < layer.size(); ++l) {
                    d0_wo_tp2[l] = d0_alloc(wo_b);
                    d0_down_tp2[l] = d0_alloc(dn_b);
                }
            }
        }

        if (ok && cudaSetDevice(dev1) != cudaSuccess) ok = false;
        auto pdev = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            p_allocs.push_back(p);
            return p;
        };
        auto punc = [&](size_t bytes) -> void* {
            void* p = ok ? tp2_alloc_uncached(std::max<size_t>(bytes, 16)) : nullptr;
            if (!p) {
                ok = false;
                return nullptr;
            }
            (void) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
            p_unc.push_back(p);
            return p;
        };

        ph = pdev(bk::nvfp4p::bytes(rows1, kE));
        psc = static_cast<float*>(pdev(4));
        const size_t pact_bytes = (size_t) Dflash2Batch::kMaxHeadRows * kE * sizeof(uint16_t);
        pact_u = punc(pact_bytes);
        pact_c = pdev(pact_bytes);
        if (pact_c) (void) cudaMemset(pact_c, 0, pact_bytes);
        plogits = static_cast<float*>(pdev((size_t) Dflash2Batch::kMaxHeadRows * (size_t) rows1 * 4));
        pws_p = static_cast<float*>(pdev(std::max<size_t>(pf, 1) * 4));
        pws_t = static_cast<int32_t*>(pdev(std::max<size_t>(tk, 1) * 4));
        if (pws_p) (void) cudaMemset(pws_p, 0, std::max<size_t>(pf, 1) * 4);
        if (pws_t) (void) cudaMemset(pws_t, 0, std::max<size_t>(tk, 1) * 4);

        if (want_tp2_layers && ok) {
            auto pz = [&](size_t bytes) -> void* {
                void* p = pdev(bytes);
                if (p) (void) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
                return p;
            };
            auto pf32 = [&](size_t n) { return static_cast<float*>(pz(n * 4)); };
            const size_t R = kDf2Block;
            pscr_layers.att_cells = cells;
            pscr_layers.x = pf32(R * kE);
            pscr_layers.xn = pf32(R * kE);
            pscr_layers.z = pf32(R * kE);
            pscr_layers.dyn = pf32(R * kDf2Dyn);
            pscr_layers.q = pf32(R * kQ2);
            pscr_layers.kb = pf32(R * kKv2);
            pscr_layers.vb = pf32(R * kKv2);
            pscr_layers.qr = pf32(R * kQ2);
            pscr_layers.act_a = pz(wg::act_bytes(kE));
            pscr_layers.act_conv = pz(wg::act_bytes(kE));
            pscr_layers.act_q = pz(wg::act_bytes(kQ2));
            pscr_layers.act_h = pz(wg::act_bytes(ff2));
            pscr_layers.att_scr = pf32(bk::gqa_decode_scratch_floats(cells, kDf2Block, kDf2Heads / 2, kDf2HeadDim));
            pmask = pf32(kE);
            penorm = pf32(kE);
            pnorm = pf32(kE);
            p_layers.resize(layer.size());
            const size_t conv_b = conv_fp4 ? bk::nvfp4p::bytes(kConvPadRows, kE) : q8_bytes(kDf2Dyn, kE);
            for (size_t l = 0; ok && l < layer.size(); ++l) {
                Dflash2Layer& pL = p_layers[l];
                pL.wq = pdev(bk::nvfp4p::bytes(kQ2, kE));
                pL.wk = pdev(bk::nvfp4p::bytes(kKv2, kE));
                pL.wv = pdev(bk::nvfp4p::bytes(kKv2, kE));
                pL.wo = pdev(bk::nvfp4p::bytes(kE, kQ2));
                pL.gate = pdev(bk::nvfp4p::bytes(ff2, kE));
                pL.up = pdev(bk::nvfp4p::bytes(ff2, kE));
                pL.down = pdev(bk::nvfp4p::bytes(kE, ff2));
                pL.fp4_scale = static_cast<float*>(pdev(kFp4Mats * 4));
                pL.conv_a = pdev(conv_b);
                pL.conv_f = pdev(conv_b);
                pL.base_a = static_cast<float*>(pdev(4 * kE * 4));
                pL.base_f = static_cast<float*>(pdev(4 * kE * 4));
                pL.attn_norm = static_cast<float*>(pdev(kE * 4));
                pL.post_norm = static_cast<float*>(pdev(kE * 4));
                pL.q_norm = static_cast<float*>(pdev(kDf2HeadDim * 4));
                pL.k_norm = static_cast<float*>(pdev(kDf2HeadDim * 4));
            }
        }

        if (ok) {
            const size_t full_sc_off = bk::nvfp4p::scale_offset(head_fp4_rows, kE);
            const size_t codes0_b = (size_t) split * kE / 2;
            const size_t codes1_b = (size_t) rows1 * kE / 2;
            const size_t sc0_b = (size_t) split * kE / 16;
            const size_t sc1_b = (size_t) rows1 * kE / 16;
            const size_t dst_sc_off = bk::nvfp4p::scale_offset(rows1, kE);
            const auto* src = static_cast<const char*>(head_fp4);
            auto* dst = static_cast<char*>(ph);
            ok = cudaMemcpyPeerAsync(dst, dev1, src + codes0_b, dev0, codes1_b, nullptr) == cudaSuccess &&
                 cudaMemcpyPeerAsync(dst + dst_sc_off, dev1, src + full_sc_off + sc0_b, dev0, sc1_b, nullptr) ==
                     cudaSuccess &&
                 cudaMemcpyPeerAsync(psc, dev1, head_fp4_scale, dev0, sizeof(float), nullptr) == cudaSuccess;
            if (want_tp2_layers && ok) {
                auto copy_row_hi = [&](const void* src0, void* dst1, int64_t full_rows, int64_t K) {
                    if (!ok) return;
                    const int64_t half_rows = full_rows / 2;
                    const size_t half_codes = (size_t) half_rows * (size_t) K / 2;
                    const size_t full_sc = bk::nvfp4p::scale_offset(full_rows, K);
                    const size_t half_sc = bk::nvfp4p::scale_offset(half_rows, K);
                    const size_t half_scales = (size_t) half_rows * (size_t) K / 16;
                    const auto* s0 = static_cast<const char*>(src0);
                    auto* d1 = static_cast<char*>(dst1);
                    ok = cudaMemcpyPeerAsync(d1, dev1, s0 + half_codes, dev0, half_codes, nullptr) == cudaSuccess &&
                         cudaMemcpyPeerAsync(d1 + half_sc, dev1, s0 + full_sc + half_scales, dev0, half_scales,
                                             nullptr) == cudaSuccess;
                };
                auto copy_p = [&](const void* src0, void* dst1, size_t b) {
                    if (!ok) return;
                    ok = cudaMemcpyPeerAsync(dst1, dev1, src0, dev0, b, nullptr) == cudaSuccess;
                };
                copy_p(mask, pmask, kE * 4);
                copy_p(embed_norm, penorm, kE * 4);
                copy_p(norm, pnorm, kE * 4);
                const size_t conv_b = conv_fp4 ? bk::nvfp4p::bytes(kConvPadRows, kE) : q8_bytes(kDf2Dyn, kE);
                const size_t wo_b = bk::nvfp4p::bytes(kE, kQ2);
                const size_t dn_b = bk::nvfp4p::bytes(kE, ff2);
                for (size_t l = 0; ok && l < layer.size(); ++l) {
                    const Dflash2Layer& L = layer[l];
                    const Dflash2Layer& pL = p_layers[l];
                    copy_row_hi(L.wq, pL.wq, kDf2Q, kE);
                    copy_row_hi(L.wk, pL.wk, kDf2KV, kE);
                    copy_row_hi(L.wv, pL.wv, kDf2KV, kE);
                    copy_row_hi(L.gate, pL.gate, geo.n_ff, kE);
                    copy_row_hi(L.up, pL.up, geo.n_ff, kE);
                    copy_p(L.fp4_scale, pL.fp4_scale, kFp4Mats * 4);
                    copy_p(L.conv_a, pL.conv_a, conv_b);
                    copy_p(L.conv_f, pL.conv_f, conv_b);
                    copy_p(L.base_a, pL.base_a, 4 * kE * 4);
                    copy_p(L.base_f, pL.base_f, 4 * kE * 4);
                    copy_p(L.attn_norm, pL.attn_norm, kE * 4);
                    copy_p(L.post_norm, pL.post_norm, kE * 4);
                    copy_p(L.q_norm, pL.q_norm, kDf2HeadDim * 4);
                    copy_p(L.k_norm, pL.k_norm, kDf2HeadDim * 4);
                    if (ok && cudaSetDevice(dev0) == cudaSuccess) {
                        dflash2_nvfp4p_split_k(L.wo, kE, kDf2Q, d0_wo_tp2[l], tmp_hi, nullptr);
                        ok = cudaSetDevice(dev1) == cudaSuccess;
                        copy_p(tmp_hi, pL.wo, wo_b);
                        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
                        if (ok && cudaSetDevice(dev0) == cudaSuccess) {
                            dflash2_nvfp4p_split_k(L.down, kE, geo.n_ff, d0_down_tp2[l], tmp_hi, nullptr);
                            ok = cudaSetDevice(dev1) == cudaSuccess;
                            copy_p(tmp_hi, pL.down, dn_b);
                            if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
                        } else {
                            ok = false;
                        }
                    } else {
                        ok = false;
                    }
                }
            }
            if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
        }

        if (tmp_hi) {
            (void) cudaSetDevice(dev0);
            (void) cudaFree(tmp_hi);
            (void) cudaSetDevice(dev1);
        }
        if (ok) break;

        (void) cudaGetLastError();
        (void) cudaSetDevice(dev1);
        for (void* p : p_allocs) (void) cudaFree(p);
        for (void* p : p_unc) tp2_free_dev(p);
        if (!d0_allocs.empty()) {
            (void) cudaSetDevice(dev0);
            for (void* p : d0_allocs) (void) cudaFree(p);
        }
        if (!want_tp2_layers) break;
        basalt::log::warn("basalt inkling2",
                          "dflash2: TP2 5-layer allocation/copy failed; falling back to TP2 head-only");
        want_tp2_layers = false;
    }

    if (!ok) {
        (void) cudaSetDevice(prev);
        return {model::Status::Error, "inkling2: dflash2: out of peer memory or P2P copy failed for head"};
    }
    (void) cudaSetDevice(prev);

    peer_dev_ = dev1;
    head_split_ = split;
    head_chunks0_ = chunks0;
    head_total_chunks_ = total_chunks;
    head_vocab1_ = vocab1;
    head_fp4_rows1_ = rows1;
    peer_head_fp4_ = ph;
    peer_head_fp4_scale_ = psc;
    peer_scr_.act_unc = pact_u;
    peer_scr_.act_cached = pact_c;
    peer_scr_.logits = plogits;
    peer_scr_.ws.partial = pws_p;
    peer_scr_.ws.tickets = pws_t;
    peer_scr_.ws.partial_floats = pf;
    peer_scr_.ws.tickets_n = tk;
    if (want_tp2_layers) {
        for (size_t l = 0; l < layer.size(); ++l) {
            layer[l].wo_tp2 = d0_wo_tp2[l];
            layer[l].down_tp2 = d0_down_tp2[l];
        }
        allocs_.insert(allocs_.end(), d0_allocs.begin(), d0_allocs.end());
        tp2_layers_ = true;
        peer_layer_ = std::move(p_layers);
        peer_embedding_ = embedding;
        if (embedding) {
            hipPointerAttribute_t attr{};
            if (hipPointerGetAttributes(&attr, embedding) == hipSuccess && attr.hostPointer != nullptr) {
                void* p_emb = nullptr;
                int p_prev = 0;
                (void) cudaGetDevice(&p_prev);
                if (cudaSetDevice(dev1) == cudaSuccess &&
                    cudaHostGetDevicePointer(&p_emb, attr.hostPointer, 0) == cudaSuccess && p_emb != nullptr) {
                    peer_embedding_ = static_cast<const uint16_t*>(p_emb);
                } else {
                    (void) cudaGetLastError();
                }
                (void) cudaSetDevice(p_prev);
            } else {
                (void) cudaGetLastError();
            }
        }
        peer_mask_ = pmask;
        peer_embed_norm_ = penorm;
        peer_norm_ = pnorm;
        peer_scr_.att_cells = pscr_layers.att_cells;
        peer_scr_.x = pscr_layers.x;
        peer_scr_.xn = pscr_layers.xn;
        peer_scr_.z = pscr_layers.z;
        peer_scr_.dyn = pscr_layers.dyn;
        peer_scr_.q = pscr_layers.q;
        peer_scr_.kb = pscr_layers.kb;
        peer_scr_.vb = pscr_layers.vb;
        peer_scr_.qr = pscr_layers.qr;
        peer_scr_.act_a = pscr_layers.act_a;
        peer_scr_.act_conv = pscr_layers.act_conv;
        peer_scr_.act_q = pscr_layers.act_q;
        peer_scr_.act_h = pscr_layers.act_h;
        peer_scr_.att_scr = pscr_layers.att_scr;
    }
    peer_allocs_ = std::move(p_allocs);
    peer_unc_allocs_ = std::move(p_unc);
    basalt::log::info("basalt inkling2",
                      want_tp2_layers
                          ? "dflash2: TP2 5-layer (16Q/4KV + split MLP) + vocab-parallel NVFP4 head ready (dev%d=%d, dev%d=%d+%d rows)"
                          : "dflash2: vocab-parallel NVFP4 head ready (dev%d=%d, dev%d=%d+%d rows)",
                      dev0, split, dev1, vocab1, rows1 - vocab1);
    return {};
}
#endif

uint64_t dflash2_session_bytes(const Pack& pack) { return pack.dflash2.present ? 4096 : 0; }

uint64_t dflash2_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran) {
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return 0;
    const uint64_t b = (uint64_t) std::min<int64_t>(ring_cells(d), positions + kDf2Block) * kDf2KV * 2;
    return (uint64_t) d.n_layers * 2ull * ((b + gran - 1) / gran * gran);
}

const Dflash2Weights::SharedScratch* Dflash2Weights::ensure_shared_scratch(std::string& err) const {
    auto* self = const_cast<Dflash2Weights*>(this);
    SharedScratch& s = self->shared_scr_;
    if (s.x != nullptr) return &s;
    const int64_t cells = ring_cells(geo);
    const size_t E = kE, ff = (size_t) geo.n_ff, R = kDf2Block, D = kDf2Drafts;
    const size_t CR_solo = std::max<size_t>(R, kSoloCommitMax);
    bool ok = true;
    auto alloc_z = [&](size_t bytes) -> void* {
        void* p = self->dev(bytes, ok);
        if (p) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        return p;
    };
    auto f = [&](size_t n) { return (float*) alloc_z(n * 4); };

    s.att_cells = cells;
    s.tap_bf16 = alloc_z(bk::wgemm::act_bytes((int64_t) kDf2Targets * kE));
    s.c_raw = f(CR_solo * E);
    s.kb = f(CR_solo * kDf2KV);
    s.vb = f(CR_solo * kDf2KV);
    s.ring_bounds = (int32_t*) alloc_z(2 * 4);
    if (ok) {
        const int32_t rb[2] = {0, (int32_t) cells};
        if (basalt::core::device_copy(s.ring_bounds, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }

    s.x = f(R * E);
    s.xn = f(R * E);
    s.z = f(R * E);
    s.dyn = f(R * kDf2Dyn);
    s.q = f(R * kDf2Q);
    s.qr = f(R * kDf2Q);
    s.attn = f(R * kDf2Q);
    s.act_a = alloc_z(bk::wgemm::act_bytes(kE));
    s.act_conv = alloc_z(bk::wgemm::act_bytes(kE));
    s.act_q = alloc_z(bk::wgemm::act_bytes(kDf2Q));
    s.act_h = alloc_z(bk::wgemm::act_bytes((int64_t) ff));
    const int head_ld = head_fp4 ? head_fp4_rows : n_vocab;
    {
        size_t pf = 0, tk = 0;
        ws_need(geo, head_ld, head_fp4 != nullptr, pf, tk);
        s.ws.partial = f(std::max<size_t>(pf, 1));
        s.ws.tickets = (int32_t*) alloc_z(std::max<size_t>(tk, 1) * 4);
        s.ws.partial_floats = pf;
        s.ws.tickets_n = tk;
    }
    s.att_scr = f(bk::gqa_decode_scratch_floats(cells, kDf2Block, kDf2Heads, kDf2HeadDim));
    s.logits = f(D * (size_t) head_ld);
    s.g = f(D * kDf2Rank);
    s.tail_lse = f(D * 2);
    s.hq = alloc_z(bk::native_q8_1_bytes(kE, (int) D));
#if defined(BASALT_HIP)
    {
        const size_t top_b = std::max<size_t>(dflash2_top16_scratch_bytes((int) D, n_vocab), 16);
        s.top_scr = tp2_alloc_uncached(top_b);
        if (!s.top_scr) ok = false;
        else {
            (void) cudaMemset(s.top_scr, 0, top_b);
            self->unc_allocs_.push_back(s.top_scr);
        }
    }
#else
    s.top_scr = alloc_z(dflash2_top16_scratch_bytes((int) D, n_vocab));
#endif
    s.cand = (int32_t*) alloc_z(D * 2 * kDf2TopK * 4);

    if (!ok) {
        err = "out of device memory for the shared DFlash 2 scratch";
        return nullptr;
    }
    return &s;
}

// ---- the session's hook -----------------------------------------------------------------------------------------------

Dflash2Hook::~Dflash2Hook() {
    for (cudaGraphExec_t g : g_stage_)
        if (g) (void) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) (void) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_full_)
        if (g) (void) cudaGraphExecDestroy(g);
#if defined(BASALT_HIP)
    if (peer_dev_ >= 0) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_);
        if (peer_stream_) (void) cudaStreamSynchronize((cudaStream_t) peer_stream_);
        for (cudaGraphExec_t g : g_peer_head_)
            if (g) (void) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t g : g_peer_full_)
            if (g) (void) cudaGraphExecDestroy(g);
        for (void* p : peer_allocs_) (void) cudaFree(p);
        for (void* p : peer_unc_allocs_) tp2_free_dev(p);
        (void) cudaSetDevice(prev);
    }
    if (kv_evt_) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(dev0_);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(kv_evt_));
        (void) cudaSetDevice(prev);
    }
    for (void* p : unc_allocs_) tp2_free_dev(p);
#endif
    for (void* p : allocs_) (void) cudaFree(p);
    for (void* p : pinned_) (void) cudaFreeHost(p);
}

void* Dflash2Hook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Hook::init(const Dflash2Weights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, std::string& err) {
    if (!w) return true;
    const Dflash2Geometry& d = w->geo;
    if (!w->ensure_shared_scratch(err)) return false;
    bool ok = true;
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    tap_ = tap;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDf2Targets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;

    // the rings: each reserves its whole range and backs it from the KV pool as the conversation grows (the session's
    // first grow takes a granule of each from the pool, and a trim keeps it)
    const int64_t cap = ring_cells(d);
    ring_ = cap;
    const size_t ring_b = (size_t) cap * kDf2KV * 2;
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; ok && l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.cap = cap;
        for (int j = 0; j < 2; ++j) {
            auto a = std::make_unique<core::ElasticArray>();
            if (!a->open(ring_b, err, 1)) ok = false;
            (j ? c.v : c.k) = reinterpret_cast<uint16_t*>(a->data());
            rings_.push_back(std::move(a));
        }
    }

    meta_d_ = (int32_t*) dev(2 * 4, ok);
    ids_d_ = (int32_t*) dev(kDf2Block * 4, ok);
    conf_d_ = (float*) dev(kDf2Block * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);

    if (!ok) {
        err = "out of device memory for the DFlash 2 session";
        return false;
    }
    w_ = w;
    return true;
}

#if defined(BASALT_HIP)
bool Dflash2Hook::attach_peer(int dev0, int peer_dev, void* peer_stream, std::string& err) {
    if (!w_ || peer_dev < 0 || !peer_stream || !w_->peer_ready() || peer_ready()) return true;
    int prev = 0;
    (void) cudaGetDevice(&prev);
    (void) cudaSetDevice(dev0);
    bool ok = true;
    std::vector<void*> new_dev0, new_unc0, new_dev1, new_unc1;
    auto a0 = [&](size_t b) -> uint32_t* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, b) != cudaSuccess) { ok = false; return nullptr; }
        (void) cudaMemset(p, 0, b);
        new_dev0.push_back(p);
        return static_cast<uint32_t*>(p);
    };
    auto u0 = [&](size_t b) -> uint32_t* {
        void* p = ok ? tp2_alloc_uncached(b) : nullptr;
        if (!p) { ok = false; return nullptr; }
        (void) cudaMemset(p, 0, b);
        new_unc0.push_back(p);
        return static_cast<uint32_t*>(p);
    };
    uint32_t* f10 = u0(64);
    uint32_t* s0s = a0(16);
    uint32_t* s0w = a0(16);

    const bool want_tp2 = w_->tp2_layers_ready();
    const Dflash2Geometry& d = w_->geo;
    const int64_t cap = cache_[0].cap;
    const size_t ring_b_half = (size_t) cap * (kDf2KV / 2) * 2;
    uint32_t *ar_f10 = nullptr, *ar_s0s = nullptr, *ar_s0w = nullptr;
    float* ar_z0[4] = {};
    void* slab0 = nullptr;
    cudaEvent_t kv_ev = nullptr;
    if (want_tp2) {
        ar_f10 = u0(64);
        ar_s0s = a0(16);
        ar_s0w = a0(16);
        for (int i = 0; i < 4; ++i)
            ar_z0[i] = reinterpret_cast<float*>(u0((size_t) kDf2Block * kE * sizeof(float)));
        slab0 = a0((size_t) d.n_layers * 2 * ring_b_half);
        if (ok && cudaEventCreateWithFlags(&kv_ev, cudaEventDisableTiming) != cudaSuccess) {
            ok = false;
            kv_ev = nullptr;
        }
    }

    if (cudaSetDevice(peer_dev) != cudaSuccess) ok = false;
    auto a1 = [&](size_t b) -> uint32_t* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, b) != cudaSuccess) { ok = false; return nullptr; }
        (void) cudaMemset(p, 0, b);
        new_dev1.push_back(p);
        return static_cast<uint32_t*>(p);
    };
    auto u1 = [&](size_t b) -> uint32_t* {
        void* p = ok ? tp2_alloc_uncached(b) : nullptr;
        if (!p) { ok = false; return nullptr; }
        (void) cudaMemset(p, 0, b);
        new_unc1.push_back(p);
        return static_cast<uint32_t*>(p);
    };
    uint32_t* f01 = u1(64);
    uint32_t* s1s = a1(16);
    uint32_t* s1w = a1(16);

    uint32_t *ar_f01 = nullptr, *ar_s1s = nullptr, *ar_s1w = nullptr;
    float* ar_z1[4] = {};
    int32_t* pmeta = nullptr;
    void* pslab = nullptr;
    if (want_tp2) {
        ar_f01 = u1(64);
        ar_s1s = a1(16);
        ar_s1w = a1(16);
        for (int i = 0; i < 4; ++i)
            ar_z1[i] = reinterpret_cast<float*>(u1((size_t) kDf2Block * kE * sizeof(float)));
        pmeta = reinterpret_cast<int32_t*>(a1(2 * sizeof(int32_t)));
        pslab = u1((size_t) d.n_layers * 2 * ring_b_half);
    }

    if (!ok) {
        (void) cudaGetLastError();
        for (void* p : new_dev1) (void) cudaFree(p);
        for (void* p : new_unc1) tp2_free_dev(p);
        (void) cudaSetDevice(dev0);
        if (kv_ev) (void) cudaEventDestroy(kv_ev);
        for (void* p : new_dev0) (void) cudaFree(p);
        for (void* p : new_unc0) tp2_free_dev(p);
        (void) cudaSetDevice(prev);
        err = "out of device memory for DFlash 2 P2P sync flags";
        return false;
    }
    (void) cudaSetDevice(prev);

    dev0_ = dev0;
    peer_dev_ = peer_dev;
    peer_stream_ = peer_stream;
    flag_1to0_ = f10;
    seq_0_sig_ = s0s;
    seq_0_wait_ = s0w;
    flag_0to1_ = f01;
    seq_1_sig_ = s1s;
    seq_1_wait_ = s1w;
    if (want_tp2) {
        tp2_layers_ = true;
        peer_kv_dirty_ = (hi_ > lo_);
        kv_evt_ = kv_ev;
        peer_meta_d_ = pmeta;
        ar_flag_1to0_ = ar_f10;
        ar_seq_0_sig_ = ar_s0s;
        ar_seq_0_wait_ = ar_s0w;
        ar_flag_0to1_ = ar_f01;
        ar_seq_1_sig_ = ar_s1s;
        ar_seq_1_wait_ = ar_s1w;
        for (int i = 0; i < 4; ++i) {
            ar_z_unc_0_[i] = ar_z0[i];
            ar_z_unc_1_[i] = ar_z1[i];
        }
        dev0_tp2_cache_.assign((size_t) d.n_layers, Cache{});
        peer_cache_.assign((size_t) d.n_layers, Cache{});
        for (int l = 0; l < d.n_layers; ++l) {
            auto* b0 = static_cast<uint8_t*>(slab0) + (size_t) l * 2 * ring_b_half;
            dev0_tp2_cache_[(size_t) l] = {reinterpret_cast<uint16_t*>(b0),
                                           reinterpret_cast<uint16_t*>(b0 + ring_b_half), cap};
            auto* b1 = static_cast<uint8_t*>(pslab) + (size_t) l * 2 * ring_b_half;
            peer_cache_[(size_t) l] = {reinterpret_cast<uint16_t*>(b1),
                                       reinterpret_cast<uint16_t*>(b1 + ring_b_half), cap};
        }
    }
    allocs_.insert(allocs_.end(), new_dev0.begin(), new_dev0.end());
    unc_allocs_.insert(unc_allocs_.end(), new_unc0.begin(), new_unc0.end());
    peer_allocs_.insert(peer_allocs_.end(), new_dev1.begin(), new_dev1.end());
    peer_unc_allocs_.insert(peer_unc_allocs_.end(), new_unc1.begin(), new_unc1.end());
    return true;
}
#endif

int Dflash2Hook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void Dflash2Hook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (!w_ || rows <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    for (int r0 = 0; r0 < rows; r0 += kSoloCommitMax) {
        const int n = std::min(kSoloCommitMax, rows - r0);
        dflash2_pack_tap_bf16(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, s.tap_bf16, stream);
        wg::Call fc;
        fc.fmt = wg::Format::Q8;
        fc.K = kDf2Targets * kE;
        fc.m[0] = mat(w_->fc_p, kE, nullptr, s.c_raw, kE);
        wg::gemm(fc, s.tap_bf16, n, s.ws, stream);
        wg::norm_pack(s.c_raw, w_->hidden_norm, d.rms_eps, kE, n, s.act_a, nullptr, stream);

        for (int l = 0; l < d.n_layers; ++l) {
            const Dflash2Layer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            wg::Call kv;
            kv.fmt = wg::Format::Nvfp4;
            kv.K = kE;
            kv.n = 2;
            kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, s.kb, kDf2KV);
            kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, s.vb, kDf2KV);
            wg::gemm(kv, s.act_a, n, s.ws, stream);

            DsCommitSegs segs;
            segs.k[0] = c.k;
            segs.v[0] = c.v;
#if defined(BASALT_HIP)
            if (tp2_layers_) {
                DsCommitSegs segs0, segs1;
                segs0.k[0] = dev0_tp2_cache_[(size_t) l].k;
                segs0.v[0] = dev0_tp2_cache_[(size_t) l].v;
                segs1.k[0] = peer_cache_[(size_t) l].k;
                segs1.v[0] = peer_cache_[(size_t) l].v;
                dflash2_kv_commit_tp2_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, n, segs, segs0,
                                            segs1, c.cap, stream);
            } else
#endif
            {
                dspark_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, n, segs, c.cap, stream);
            }
        }
    }
}

void Dflash2Hook::commit_prompt_window(const int32_t* pos_d, int64_t pos0, int rows, int row0, int64_t prompt_end,
                                       void* stream) {
    if (!w_ || rows <= 0) return;
    int skip = 0;
    if (prompt_end > 0) {
        const int64_t keep_from = prompt_end - cache_[0].cap;
        if (pos0 + rows <= keep_from) return;
        if (pos0 < keep_from) {
            skip = (int) (keep_from - pos0);
            rows -= skip;
        }
    }
    commit(pos_d + skip, rows, stream, row0 + skip);
}

void Dflash2Hook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq,
                                const DsparkHook::PromptScratch& ps, void* stream, int64_t pos0, int64_t prompt_end) {
    if (!w_ || rows <= 0) return;
    const int orig_rows = rows;
    int skip = 0;
    if (prompt_end > 0) {
        const int64_t cap = cache_[0].cap;
        const int64_t keep_from = prompt_end - cap;
        if (pos0 + rows <= keep_from) return;
        if (pos0 < keep_from) {
            skip = (int) (keep_from - pos0);
            rows -= skip;
        }
    }
    if (rows <= kSoloCommitMax) {
        commit(pos_d + skip, rows, stream, skip);
        return;
    }
    namespace pm = basalt::prefill::mmq;
    const Dflash2Geometry& d = w_->geo;
    const auto& scr = w_->shared_scr_;
    const int64_t cap = cache_[0].cap;
    const int keep = (int) std::min<int64_t>(rows, cap);
    const int r0 = skip + (rows - keep);
    if (keep != orig_rows && keep != cap) {
        commit(pos_d + r0, keep, stream, r0);
        return;
    }
    const int32_t* bounds = keep == orig_rows ? ps.bounds : scr.ring_bounds;

    float* acc = ps.mix;
    float* tmp = ps.mix + (size_t) keep * kE;
    const size_t fc_slice_b = q8_bytes(kE, kE);
    for (int k = 0; k < kDf2Targets; ++k) {
        pm::quantize(tap(k) + (size_t) r0 * kE, nullptr, ps.xq, 8, kE, kE, keep, stream);
        pm::Product p;
        p.type = 8;
        p.w_rows = kE;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kE, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kE;
        p.w = static_cast<const uint8_t*>(w_->fc_q8) + (size_t) k * fc_slice_b;
        p.dst = k == 0 ? acc : tmp;
        mmq.run(p, stream);
        if (k > 0) bk::add_scaled(acc, tmp, nullptr, (int64_t) keep * kE, stream);
    }
    bk::rms_norm_rows(acc, w_->hidden_norm, keep, kE, d.rms_eps, tmp, stream);
    pm::quantize(tmp, nullptr, ps.xq, 8, kE, kE, keep, stream);

    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        const Cache& c = cache_[(size_t) l];
        pm::Product p;
        p.type = 8;
        p.w_rows = kDf2KV;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kDf2KV, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kDf2KV;
        p.w = static_cast<const uint8_t*>(L.wk_q8);
        p.dst = ps.kb;
        mmq.run(p, stream);
        p.w = static_cast<const uint8_t*>(L.wv_q8);
        p.dst = ps.vb;
        mmq.run(p, stream);
        DsCommitSegs segs;
        segs.k[0] = c.k;
        segs.v[0] = c.v;
#if defined(BASALT_HIP)
        if (tp2_layers_) {
            DsCommitSegs segs0, segs1;
            segs0.k[0] = dev0_tp2_cache_[(size_t) l].k;
            segs0.v[0] = dev0_tp2_cache_[(size_t) l].v;
            segs1.k[0] = peer_cache_[(size_t) l].k;
            segs1.v[0] = peer_cache_[(size_t) l].v;
            dflash2_kv_commit_tp2_batch(ps.kb, ps.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, keep, segs, segs0,
                                        segs1, c.cap, stream);
        } else
#endif
        {
            dspark_kv_commit_batch(ps.kb, ps.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, keep, segs, c.cap, stream);
        }
    }
}

void Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    const int64_t cap = cache_[0].cap;
    const int64_t end = pos0 + rows;
    const int64_t start = rows > cap ? end - cap : pos0;
    if (pos0 == 0 || start > hi_ || end < lo_) lo_ = start;
    else lo_ = std::max(std::min(lo_, start), end - cap);
    hi_ = end;
}

void Dflash2Hook::stage(int k, int n, void* stream, bool use_peer, bool use_tp2) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const auto& s = w.shared_scr_;
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    const int n_q = use_tp2 ? kDf2Heads / 2 : kDf2Heads;
    const int n_kv = use_tp2 ? kDf2KvHeads / 2 : kDf2KvHeads;
    const int q_dim = n_q * kDf2HeadDim;
    const int kv_dim = n_kv * kDf2HeadDim;
    const int ff_cur = use_tp2 ? d.n_ff / 2 : d.n_ff;

    if (k == 0) {
        dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, kDf2Block, 1, s.x, stream);
        wg::norm_pack(s.x, w.layer[0].attn_norm, d.rms_eps, kE, kDf2Block, s.act_a, s.xn, stream);
    }
    if (k > 0) {
        const Dflash2Layer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = q_dim;
        o.m[0] = mat(use_tp2 ? L.wo_tp2 : L.wo, kE, sc + 3, s.z, kE);
        wg::gemm(o, s.act_q, kDf2Block, s.ws, stream);
#if defined(BASALT_HIP)
        if (use_tp2) {
            dflash2_tp2_push_z(s.z, ar_z_unc_1_, kDf2Block, ar_seq_0_sig_, ar_flag_0to1_, df2_sys_wb_enabled(), stream);
            dflash2_tp2_ar_conv2_add_norm_pack(s.z, ar_z_unc_0_, ar_seq_0_wait_, ar_flag_1to0_, s.dyn, kDf2Dyn,
                                               L.base_a, kDf2Block, 1, s.x, L.post_norm, d.rms_eps, s.act_a, s.xn,
                                               stream);
        } else
#endif
        {
            dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.x, L.post_norm, d.rms_eps, s.act_a,
                                        s.xn, stream);
        }

        const void* gu_act = s.act_a;
#if defined(BASALT_HIP)
        dflash2_conv_gemm_pack(L.conv_f, sc + 8, w.conv_fp4, s.act_a, s.xn, L.base_f, kDf2Block, 1, s.dyn, kDf2Dyn,
                               s.act_conv, s.ws.partial, s.ws.tickets, stream);
        gu_act = s.act_conv;
#else
        wg::Call cf;
        cf.fmt = wg::Format::Q8;
        cf.K = kE;
        cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(cf, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.act_a, nullptr, stream);
#endif

        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        if (use_tp2) {
            const size_t gu_sc = bk::nvfp4p::scale_offset(d.n_ff, kE);
            gu.m[0] = wg::Matrix{static_cast<const uint8_t*>(L.gate), ff_cur, sc + 4, nullptr, ff_cur,
                                 static_cast<const uint8_t*>(L.gate) + gu_sc};
            gu.m[1] = wg::Matrix{static_cast<const uint8_t*>(L.up), ff_cur, sc + 5, nullptr, ff_cur,
                                 static_cast<const uint8_t*>(L.up) + gu_sc};
        } else {
            gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
            gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        }
        gu.act_out = s.act_h;
        wg::gemm(gu, gu_act, kDf2Block, s.ws, stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = ff_cur;
        dn.m[0] = mat(use_tp2 ? L.down_tp2 : L.down, kE, sc + 6, s.z, kE);
        wg::gemm(dn, s.act_h, kDf2Block, s.ws, stream);
#if defined(BASALT_HIP)
        if (use_tp2) {
            dflash2_tp2_push_z(s.z, ar_z_unc_1_, kDf2Block, ar_seq_0_sig_, ar_flag_0to1_, df2_sys_wb_enabled(), stream);
            if (k < d.n_layers) {
                dflash2_tp2_ar_conv2_add_norm_pack(s.z, ar_z_unc_0_, ar_seq_0_wait_, ar_flag_1to0_, s.dyn, kDf2Dyn,
                                                   L.base_f, kDf2Block, 1, s.x, w.layer[(size_t) k].attn_norm,
                                                   d.rms_eps, s.act_a, s.xn, stream);
            } else {
                dflash2_tp2_ar_conv2_add(s.z, ar_z_unc_0_, ar_seq_0_wait_, ar_flag_1to0_, s.dyn, kDf2Dyn, L.base_f,
                                         kDf2Block, 1, s.x, stream);
            }
        } else
#endif
        {
            if (k < d.n_layers) {
                dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x,
                                            w.layer[(size_t) k].attn_norm, d.rms_eps, s.act_a, s.xn, stream);
            } else {
                dflash2_conv2_add(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x, stream);
            }
        }
    }
    if (k < d.n_layers) {
        const Dflash2Layer& L = w.layer[(size_t) k];
        const Cache& c = use_tp2 ? dev0_tp2_cache_[(size_t) k] : cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        const void* qkv_act = s.act_a;
#if defined(BASALT_HIP)
        dflash2_conv_gemm_pack(L.conv_a, sc + 7, w.conv_fp4, s.act_a, s.xn, L.base_a, kDf2Block, 1, s.dyn, kDf2Dyn,
                               s.act_conv, s.ws.partial, s.ws.tickets, stream);
        qkv_act = s.act_conv;
#else
        wg::Call ca;
        ca.fmt = wg::Format::Q8;
        ca.K = kE;
        ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(ca, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.act_a, nullptr, stream);
#endif

        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        if (use_tp2) {
            qkv.m[0] = wg::Matrix{static_cast<const uint8_t*>(L.wq), q_dim, sc + 0, s.q, q_dim,
                                  static_cast<const uint8_t*>(L.wq) + bk::nvfp4p::scale_offset(kDf2Q, kE)};
            qkv.m[1] = wg::Matrix{static_cast<const uint8_t*>(L.wk), kv_dim, sc + 1, s.kb, kv_dim,
                                  static_cast<const uint8_t*>(L.wk) + bk::nvfp4p::scale_offset(kDf2KV, kE)};
            qkv.m[2] = wg::Matrix{static_cast<const uint8_t*>(L.wv), kv_dim, sc + 2, s.vb, kv_dim,
                                  static_cast<const uint8_t*>(L.wv) + bk::nvfp4p::scale_offset(kDf2KV, kE)};
        } else {
            qkv.m[0] = mat(L.wq, kDf2Q, sc + 0, s.q, kDf2Q);
            qkv.m[1] = mat(L.wk, kDf2KV, sc + 1, s.kb, kDf2KV);
            qkv.m[2] = mat(L.wv, kDf2KV, sc + 2, s.vb, kDf2KV);
        }
        wg::gemm(qkv, qkv_act, kDf2Block, s.ws, stream);

        DsBatchKv kv;
        kv.k[0] = c.k;
        kv.v[0] = c.v;
        dflash2_block_qk_prep_batch(s.q, s.kb, s.vb, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, kDf2Block, 1,
                                    s.qr, kv, c.cap, stream, n_q, n_kv);
        return;
    }

#if defined(BASALT_HIP)
    if (use_peer && w.peer_ready()) {
        if (use_tp2) {
            dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, nullptr, stream);
        } else {
            dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, nullptr, stream,
                                    w.peer_scr_.act_unc, seq_0_sig_, seq_0_sig_ + 1, flag_0to1_,
                                    df2_sys_wb_enabled());
        }
        {
            wg::Call hc;
            hc.fmt = wg::Format::Nvfp4;
            hc.K = kE;
            hc.m[0] = wg::Matrix{static_cast<const uint8_t*>(w.head_fp4), w.head_split_, w.head_fp4_scale,
                                 s.logits, w.head_split_,
                                 static_cast<const uint8_t*>(w.head_fp4) + bk::nvfp4p::scale_offset(w.head_fp4_rows, kE)};
            wg::gemm(hc, s.act_a, n, s.ws, stream);
        }
        wg::Call sc_call;
        sc_call.fmt = wg::Format::Bf16;
        sc_call.K = kE;
        sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, s.g, kDf2Rank);
        wg::gemm(sc_call, s.act_a, n, s.ws, stream);

        dflash2_top16_part(s.logits, n, w.head_split_, 0, w.head_total_chunks_, 0, d.logit_softcap, s.top_scr, true,
                           stream, w.head_split_);
        dspark_p2p_wait(seq_0_wait_, flag_1to0_, stream);
        dflash2_top16_rescore(w.head, false, s.hq, n, w.n_vocab, d.logit_softcap, s.top_scr, s.cand, s.tail_lse, stream);
    } else
#endif
    {
        dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, nullptr, stream);
        const int head_ld = w.head_fp4 ? w.head_fp4_rows : w.n_vocab;
        {
            wg::Call hc;
            hc.fmt = w.head_fp4 ? wg::Format::Nvfp4 : wg::Format::Q8;
            hc.K = kE;
            hc.m[0] = mat(w.head_fp4 ? w.head_fp4 : w.head, head_ld, w.head_fp4_scale, s.logits, head_ld);
            wg::gemm(hc, s.act_a, n, s.ws, stream);
        }

        wg::Call sc_call;
        sc_call.fmt = wg::Format::Bf16;
        sc_call.K = kE;
        sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, s.g, kDf2Rank);
        wg::gemm(sc_call, s.act_a, n, s.ws, stream);

#if defined(BASALT_HIP)
        dflash2_top16(s.logits, w.head, false, s.hq, n, w.n_vocab, d.logit_softcap, s.top_scr, s.cand, s.tail_lse,
                      stream, head_ld);
#else
        dflash2_top16(s.logits, w.head, true, s.hq, n, w.n_vocab, d.logit_softcap, s.top_scr, s.cand, s.tail_lse, stream,
                      head_ld);
#endif
    }
    dflash2_select(meta_d_, 2, s.cand, s.tail_lse, s.g, w.pred, w.succ, 1, n, d.logit_softcap, ids_d_, kDf2Block,
                   conf_d_, kDf2Block, stream);
    (void) cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    (void) cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

#if defined(BASALT_HIP)
void Dflash2Hook::stage_peer_head(int n, void* peer_stream) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const auto& s = w.shared_scr_;
    namespace wg = bk::wgemm;
    const size_t act_b = (size_t) n * kE * sizeof(uint16_t);
    dspark_p2p_wait_copy(seq_1_wait_, flag_0to1_, w.peer_scr_.act_unc, w.peer_scr_.act_cached, act_b, peer_stream);
    {
        wg::Call hc;
        hc.fmt = wg::Format::Nvfp4;
        hc.K = kE;
        hc.m[0] = wg::Matrix{static_cast<const uint8_t*>(w.peer_head_fp4_), w.head_fp4_rows1_, w.peer_head_fp4_scale_,
                             w.peer_scr_.logits, w.head_fp4_rows1_};
        wg::gemm(hc, w.peer_scr_.act_cached, n, w.peer_scr_.ws, peer_stream);
    }
    dflash2_top16_part(w.peer_scr_.logits, n, w.head_vocab1_, w.head_split_, w.head_total_chunks_, w.head_chunks0_,
                       d.logit_softcap, s.top_scr, true, peer_stream, w.head_fp4_rows1_);
    const uint8_t* peer_tail = static_cast<const uint8_t*>(s.top_scr) +
                               (size_t) n * w.head_total_chunks_ * kDf2TopK * sizeof(float2) +
                               ((size_t) n * w.head_total_chunks_ - 1) * sizeof(float2);
    dspark_p2p_signal_done(peer_tail, seq_1_sig_, flag_1to0_, peer_stream);
}

void Dflash2Hook::stage_peer_tp2(int n, void* peer_stream, bool block_win, int64_t pos, int64_t win) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const auto& ps = w.peer_scr_;
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    constexpr int kQ2 = kDf2Q / 2;
    constexpr int kKv2 = kDf2KV / 2;
    const int ff2 = d.n_ff / 2;
    const bool sys_wb = df2_sys_wb_enabled();

    dflash2_block_inputs_batch(w.peer_embedding_ ? w.peer_embedding_ : w.embedding, peer_meta_d_, w.peer_embed_norm_,
                               w.target_eps, w.peer_mask_, kDf2Block, 1, ps.x, peer_stream);
    wg::norm_pack(ps.x, w.peer_layer_[0].attn_norm, d.rms_eps, kE, kDf2Block, ps.act_a, ps.xn, peer_stream);

    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w.peer_layer_[(size_t) l];
        const Cache& pc = peer_cache_[(size_t) l];
        const float* sc = L.fp4_scale;

        dflash2_conv_gemm_pack(L.conv_a, sc + 7, w.conv_fp4, ps.act_a, ps.xn, L.base_a, kDf2Block, 1, ps.dyn, kDf2Dyn,
                               ps.act_conv, ps.ws.partial, ps.ws.tickets, peer_stream);

        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kQ2, sc + 0, ps.q, kQ2);
        qkv.m[1] = mat(L.wk, kKv2, sc + 1, ps.kb, kKv2);
        qkv.m[2] = mat(L.wv, kKv2, sc + 2, ps.vb, kKv2);
        wg::gemm(qkv, ps.act_conv, kDf2Block, ps.ws, peer_stream);

        DsBatchKv kv;
        kv.k[0] = pc.k;
        kv.v[0] = pc.v;
        dflash2_block_qk_prep_batch(ps.q, ps.kb, ps.vb, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, peer_meta_d_,
                                    kDf2Block, 1, ps.qr, kv, pc.cap, peer_stream, kDf2Heads / 2, kDf2KvHeads / 2);

        if (!block_win) {
            bk::gqa_window_attn_dev(ps.qr, pc.k, pc.v, kDf2Heads / 2, kDf2KvHeads / 2, kDf2HeadDim, peer_meta_d_ + 1,
                                    kDf2Block, d.window, pc.cap, ps.att_scr, ps.att_cells, df2_attn_splits(), nullptr,
                                    nullptr, peer_stream, false, nullptr, nullptr, static_cast<uint16_t*>(ps.act_q));
        } else {
            const int64_t cells = pos + kDf2Block - std::max<int64_t>(0, pos - win + 1) + 64;
            bk::gqa_window_attn(ps.qr, pc.k, pc.v, kDf2Heads / 2, kDf2KvHeads / 2, kDf2HeadDim, pos, kDf2Block,
                                pos + kDf2Block, win, pc.cap, ps.att_scr, std::min(ps.att_cells, cells), nullptr,
                                peer_stream, true, static_cast<uint16_t*>(ps.act_q));
        }

        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kQ2;
        o.m[0] = mat(L.wo, kE, sc + 3, ps.z, kE);
        wg::gemm(o, ps.act_q, kDf2Block, ps.ws, peer_stream);
        dflash2_tp2_push_z(ps.z, ar_z_unc_0_, kDf2Block, ar_seq_1_sig_, ar_flag_1to0_, sys_wb, peer_stream);
        dflash2_tp2_ar_conv2_add_norm_pack(ps.z, ar_z_unc_1_, ar_seq_1_wait_, ar_flag_0to1_, ps.dyn, kDf2Dyn, L.base_a,
                                           kDf2Block, 1, ps.x, L.post_norm, d.rms_eps, ps.act_a, ps.xn, peer_stream);

        dflash2_conv_gemm_pack(L.conv_f, sc + 8, w.conv_fp4, ps.act_a, ps.xn, L.base_f, kDf2Block, 1, ps.dyn, kDf2Dyn,
                               ps.act_conv, ps.ws.partial, ps.ws.tickets, peer_stream);

        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, ff2, sc + 4, nullptr, ff2);
        gu.m[1] = mat(L.up, ff2, sc + 5, nullptr, ff2);
        gu.act_out = ps.act_h;
        wg::gemm(gu, ps.act_conv, kDf2Block, ps.ws, peer_stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = ff2;
        dn.m[0] = mat(L.down, kE, sc + 6, ps.z, kE);
        wg::gemm(dn, ps.act_h, kDf2Block, ps.ws, peer_stream);
        dflash2_tp2_push_z(ps.z, ar_z_unc_0_, kDf2Block, ar_seq_1_sig_, ar_flag_1to0_, sys_wb, peer_stream);
        if (l + 1 < d.n_layers) {
            dflash2_tp2_ar_conv2_add_norm_pack(ps.z, ar_z_unc_1_, ar_seq_1_wait_, ar_flag_0to1_, ps.dyn, kDf2Dyn,
                                               L.base_f, kDf2Block, 1, ps.x, w.peer_layer_[(size_t) l + 1].attn_norm,
                                               d.rms_eps, ps.act_a, ps.xn, peer_stream);
        } else {
            dflash2_tp2_ar_conv2_add(ps.z, ar_z_unc_1_, ar_seq_1_wait_, ar_flag_0to1_, ps.dyn, kDf2Dyn, L.base_f,
                                     kDf2Block, 1, ps.x, peer_stream);
        }
    }

    dflash2_norm_draft_pack(ps.x, w.peer_norm_, d.rms_eps, kDf2Block, 1, n, ps.act_cached, nullptr, nullptr, peer_stream);
    {
        wg::Call hc;
        hc.fmt = wg::Format::Nvfp4;
        hc.K = kE;
        hc.m[0] = wg::Matrix{static_cast<const uint8_t*>(w.peer_head_fp4_), w.head_fp4_rows1_, w.peer_head_fp4_scale_,
                             ps.logits, w.head_fp4_rows1_};
        wg::gemm(hc, ps.act_cached, n, ps.ws, peer_stream);
    }
    dflash2_top16_part(ps.logits, n, w.head_vocab1_, w.head_split_, w.head_total_chunks_, w.head_chunks0_,
                       d.logit_softcap, w.shared_scr_.top_scr, true, peer_stream, w.head_fp4_rows1_);
    const uint8_t* peer_tail = static_cast<const uint8_t*>(w.shared_scr_.top_scr) +
                               (size_t) n * w.head_total_chunks_ * kDf2TopK * sizeof(float2) +
                               ((size_t) n * w.head_total_chunks_ - 1) * sizeof(float2);
    dspark_p2p_signal_done(peer_tail, seq_1_sig_, flag_1to0_, peer_stream);
}

void Dflash2Hook::sync_peer_kv(void* stream) {
    if (!peer_kv_dirty_ || !tp2_layers_) return;
    const Dflash2Geometry& d = w_->geo;
    for (int l = 0; l < d.n_layers; ++l) {
        const Cache& c = cache_[(size_t) l];
        dflash2_kv_extract_tp2(c.k, c.v, dev0_tp2_cache_[(size_t) l].k, dev0_tp2_cache_[(size_t) l].v,
                               peer_cache_[(size_t) l].k, peer_cache_[(size_t) l].v, lo_, hi_, c.cap, stream);
    }
    peer_kv_dirty_ = false;
}
#endif

bool Dflash2Hook::full_graph(int n, void* stream) {
    cudaGraphExec_t& g = g_full_[n];
    const cudaStream_t st = (cudaStream_t) stream;
#if defined(BASALT_HIP)
    const bool use_peer = peer_ready();
    const bool use_tp2 = tp2_layers_ready();
#else
    constexpr bool use_peer = false;
    constexpr bool use_tp2 = false;
#endif
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const Dflash2Geometry& d = w_->geo;
        const auto& s = w_->shared_scr_;
        stage(0, n, stream, use_peer, use_tp2);
        for (int k = 1; k <= d.n_layers; ++k) {
            const Cache& c = use_tp2 ? dev0_tp2_cache_[(size_t) k - 1] : cache_[(size_t) k - 1];
            bk::gqa_window_attn_dev(s.qr, c.k, c.v, use_tp2 ? kDf2Heads / 2 : kDf2Heads,
                                    use_tp2 ? kDf2KvHeads / 2 : kDf2KvHeads, kDf2HeadDim, meta_d_ + 1, kDf2Block,
                                    d.window, c.cap, s.att_scr, s.att_cells, df2_attn_splits(), nullptr, nullptr,
                                    stream, false, nullptr, nullptr, static_cast<uint16_t*>(s.act_q));
            stage(k, n, stream, use_peer, use_tp2);
        }
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) (void) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt inkling2", "dflash2: fused graph failed (%s); falling back to stage graphs",
                              cudaGetErrorString(ci));
            return false;
        }
    }
#if defined(BASALT_HIP)
    cudaGraphExec_t& pg_exec = use_tp2 ? g_peer_full_[n] : g_peer_head_[n];
    if (use_peer && !pg_exec) {
        (void) cudaSetDevice(peer_dev_);
        cudaGraph_t pg = nullptr;
        const cudaStream_t pst = (cudaStream_t) peer_stream_;
        cudaError_t pci = cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal);
        if (pci == cudaSuccess) {
            try {
                if (use_tp2) stage_peer_tp2(n, peer_stream_);
                else stage_peer_head(n, peer_stream_);
            } catch (...) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(pst, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                    cudaGraph_t dummy = nullptr;
                    (void) cudaStreamEndCapture(pst, &dummy);
                    if (dummy) (void) cudaGraphDestroy(dummy);
                }
                (void) cudaSetDevice(dev0_);
                (void) cudaGraphExecDestroy(g);
                g = nullptr;
                throw;
            }
            const cudaError_t pce = cudaStreamEndCapture(pst, &pg);
            pci = pce == cudaSuccess ? cudaGraphInstantiateWithFlags(&pg_exec, pg, 0) : pce;
            if (pg) (void) cudaGraphDestroy(pg);
        }
        if (pci != cudaSuccess) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(pst, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                cudaGraph_t dummy = nullptr;
                (void) cudaStreamEndCapture(pst, &dummy);
                if (dummy) (void) cudaGraphDestroy(dummy);
            }
        }
        (void) cudaSetDevice(dev0_);
        if (pci != cudaSuccess) {
            (void) cudaGetLastError();
            pg_exec = nullptr;
            (void) cudaGraphExecDestroy(g);
            g = nullptr;
            basalt::log::warn("basalt inkling2", "dflash2: peer graph failed (%s); falling back to non-graph",
                              cudaGetErrorString(pci));
            return false;
        }
    }
    bool peer_launched_async = false;
    if (use_peer && peer_launcher_) {
        peer_launched_async = peer_launcher_(peer_launcher_ctx_, peer_dev_, peer_stream_, pg_exec);
    }
#endif
    if (cudaGraphLaunch(g, st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(BASALT_HIP)
    if (use_peer && !peer_launched_async) {
        (void) cudaSetDevice(peer_dev_);
        const cudaError_t le1 = cudaGraphLaunch(pg_exec, (cudaStream_t) peer_stream_);
        (void) cudaSetDevice(dev0_);
        if (le1 != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
#endif
    return true;
}

bool Dflash2Hook::stage_graph(int k, int n, void* stream) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[k] : g_head_[n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage(k, n, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt inkling2", "dflash2: block graph failed (%s); running without graphs",
                              cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    n = std::min(n, kDf2Drafts);
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < lo_ || pos + kDf2Block > backed_cells()) return {};

    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (!stream) graphs_ = false;
#if defined(BASALT_HIP)
    if (!df2_graphs_enabled()) graphs_ = false;
    const bool use_tp2 = tp2_layers_ready();
    if (use_tp2) {
        sync_peer_kv(stream);
        (void) cudaEventRecord(static_cast<cudaEvent_t>(kv_evt_), (cudaStream_t) stream);
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_);
        (void) cudaStreamWaitEvent((cudaStream_t) peer_stream_, static_cast<cudaEvent_t>(kv_evt_), 0);
        (void) cudaMemcpyAsync(peer_meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                               (cudaStream_t) peer_stream_);
        (void) cudaSetDevice(prev);
    }
#else
    constexpr bool use_tp2 = false;
#endif
    try {
        int64_t win = d.window;
        bool block_win = false;
        window_range(d, pos, lo_, win, block_win);
        if (!block_win && graphs_ && full_graph(n, stream)) {
            pending_ = n;
            return {};
        }
#if defined(BASALT_HIP)
        if (use_tp2) {
            int prev = 0;
            (void) cudaGetDevice(&prev);
            (void) cudaSetDevice(peer_dev_);
            stage_peer_tp2(n, peer_stream_, block_win, pos, win);
            (void) cudaSetDevice(prev);
        }
#endif
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0) {
                const Cache& c = use_tp2 ? dev0_tp2_cache_[(size_t) k - 1] : cache_[(size_t) k - 1];
                const int64_t cells = pos + kDf2Block - std::max<int64_t>(0, pos - win + 1) + 64;
                bk::gqa_window_attn(s.qr, c.k, c.v, use_tp2 ? kDf2Heads / 2 : kDf2Heads,
                                    use_tp2 ? kDf2KvHeads / 2 : kDf2KvHeads, kDf2HeadDim, pos, kDf2Block,
                                    pos + kDf2Block, win, c.cap, s.att_scr, std::min(s.att_cells, cells), nullptr,
                                    stream, block_win, static_cast<uint16_t*>(s.act_q));
            }
            if (use_tp2 || !graphs_ || !stage_graph(k, n, stream)) {
                if (!use_tp2) graphs_ = false;
                stage(k, n, stream, use_tp2, use_tp2);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    pending_ = n;
    return {};
}

model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_ != nullptr) {
        Dflash2Batch* owner = batch_owner_;
        const int slot = batch_slot_, pend = pending_;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        pending_ = 0;
        return owner->take(slot, pend, ids, conf, max_n, n);
    }
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int lim = std::min(pending_, max_n);
    for (int i = 0; i < lim; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
        ++n;
    }
    pending_ = 0;
    return {};
}

void Dflash2Hook::count_cells() {
    cells_ = ring_;
    for (const auto& a : rings_) cells_ = std::min<int64_t>(cells_, (int64_t) (a->backed() / (kDf2KV * 2)));
}

uint64_t Dflash2Hook::grow_bytes(int64_t positions) const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->growth((uint64_t) ring_cells_for(positions) * kDf2KV * 2);
    return n;
}

bool Dflash2Hook::ensure(int64_t positions, std::string& err) {
    if (ring_cells_for(positions) <= cells_) return true;
    const uint64_t bytes = (uint64_t) ring_cells_for(positions) * kDf2KV * 2;
    for (const auto& a : rings_)
        if (!a->ensure(bytes, 0, err)) {
            err = "the drafter's rings cannot grow to " + std::to_string(positions) + " positions: " + err;
            count_cells();
            return false;
        }
    count_cells();
    return true;
}

void Dflash2Hook::trim(int64_t positions) {
    const uint64_t keep = (uint64_t) ring_cells_for(std::max<int64_t>(positions, 1)) * kDf2KV * 2;
    for (const auto& a : rings_) a->trim(keep);
    count_cells();
}

uint64_t Dflash2Hook::backing_bytes() const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->backed();
    return n;
}

bool Dflash2Hook::out_of_memory() const {
    for (const auto& a : rings_)
        if (a->out_of_memory()) return true;
    return false;
}

bool Dflash2Hook::usable() const {
    for (const auto& a : rings_)
        if (!a->usable()) return false;
    return true;
}

size_t Dflash2Hook::running_bytes() const {
    if (!w_) return 0;
    size_t n = kRunHeadBytes;
    for (const Cache& c : cache_) n += 2 * (size_t) c.cap * kDf2KV * 2;
    return n;
}

// All 5 DFlash 2 layers are sliding-window rings (cell p at p % cap) with intra-block 2-tap convolutions, so
// RunningState carries both the GPU KV rings and the valid context span below `pos` (as dense::Session does).
void Dflash2Hook::running_state(int64_t pos, bool save, core::RunningState& st) const {
    if (!w_) return;
    if (save) {
        const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
        const int64_t valid = (pos >= lo_ && pos <= hi_)
                                  ? std::clamp<int64_t>(pos - lo_, 0, std::min<int64_t>(W, pos))
                                  : 0;
        const int64_t h[2] = {pos, valid};
        st.head.insert(st.head.end(), reinterpret_cast<const uint8_t*>(h),
                       reinterpret_cast<const uint8_t*>(h) + sizeof(h));
    } else {
        st.head.insert(st.head.end(), kRunHeadBytes, 0);
    }
    // the cells positions up to pos + a block sit in (the ring's first ones until it wraps): backed while the session
    // holds pos
    const size_t cells = (size_t) ring_cells_for(pos);
    for (const Cache& c : cache_) {
        st.regions.push_back({c.k, cells * kDf2KV * 2});
        st.regions.push_back({c.v, cells * kDf2KV * 2});
    }
}

bool Dflash2Hook::running_restored(int64_t pos, const uint8_t* head) {
    if (!w_) return true;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    if (!head) {
        lo_ = hi_ = pos;
        return false;
    }
    int64_t h[2] = {};
    std::memcpy(h, head, sizeof(h));
    const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
    if (h[0] != pos || h[1] < 0 || h[1] > W || h[1] > pos) {
        lo_ = hi_ = pos;
        return false;
    }
    lo_ = pos - h[1];
    hi_ = pos;
#if defined(BASALT_HIP)
    peer_kv_dirty_ = tp2_layers_;
#endif
    return true;
}

// DFlash 2 has no full-attention layers: its 5 sliding-window rings travel in RunningState (`state_a`).
bool Dflash2Hook::save_cells(int64_t positions, void* stream) const {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells()) return false;
    return !stream || cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

bool Dflash2Hook::restore_cells(size_t kv_size, size_t at, int64_t positions, void* stream) {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells() || at != kv_size) return false;
    if (stream && cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return false;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    lo_ = hi_ = positions;   // empty until running_restored mounts the matching ring window
#if defined(BASALT_HIP)
    peer_kv_dirty_ = tp2_layers_;
#endif
    return true;
}

// ---- multi-session batched DFlash 2 commit & draft -------------------------------------------------------------------

Dflash2Batch::~Dflash2Batch() {
    for (auto& kv : g_batch_)
        if (kv.second) (void) cudaGraphExecDestroy(kv.second);
#if defined(BASALT_HIP)
    if (peer_dev_sync_ >= 0) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_sync_);
        if (peer_stream_sync_) (void) cudaStreamSynchronize((cudaStream_t) peer_stream_sync_);
        for (cudaGraphExec_t g : g_peer_head_)
            if (g) (void) cudaGraphExecDestroy(g);
        (void) cudaSetDevice(prev);
    }
    for (void* p : unc_allocs_) tp2_free_dev(p);
#endif
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Dflash2Batch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Batch::init(const Dflash2Weights* w, int max_sessions, int max_rows, int tap_rows, float* tap, std::string& err) {
    if (!w || max_sessions <= 1) return true;
    namespace wg = bk::wgemm;
    const Dflash2Geometry& d = w->geo;
    const size_t E = kE, ff = (size_t) d.n_ff;
    const int S_all = std::min(max_sessions, (int) bk::kWindowSegsMax);
    const int CR = S_all * kDf2Block;      // block rows of a pass
    const int CD = S_all * kHeadDrafts;    // draft rows of a head pass
    const int CG = (std::max({CR, CD, max_rows}) + wg::kRows - 1) / wg::kRows;   // row groups of the widest product
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };

    max_sessions_ = S_all;
    max_rows_ = max_rows;
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;

    const int CM = std::max(max_rows, wg::kRows);   // commit rows
    c_tap_bf16_ = dev((size_t) CM * kDf2Targets * E * sizeof(uint16_t), ok);
    c_raw_ = f((size_t) CM * E);
    c_act_ = dev((size_t) CM * E * sizeof(uint16_t), ok);
    c_kb_ = f((size_t) max_rows * kDf2KV);
    c_vb_ = f((size_t) max_rows * kDf2KV);

    x_ = f((size_t) CR * E);
    xn_ = f((size_t) CR * E);
    z_ = f((size_t) CR * E);
    dyn_ = f((size_t) CR * kDf2Dyn);
    q_ = f((size_t) CR * kDf2Q);
    kb_ = f((size_t) CR * kDf2KV);
    vb_ = f((size_t) CR * kDf2KV);
    qr_ = f((size_t) CR * kDf2Q);
    attn_ = f((size_t) CR * kDf2Q);
    act_a_ = dev((size_t) CR * E * sizeof(uint16_t), ok);
    act_conv_ = dev((size_t) CR * E * sizeof(uint16_t), ok);
    act_q_ = dev((size_t) CR * kDf2Q * sizeof(uint16_t), ok);
    act_h_ = dev((size_t) CR * ff * sizeof(uint16_t), ok);
#if !defined(BASALT_HIP)
    a4_ = dev(bp::fp4_dense::act_bytes(CR, (int64_t) std::max<size_t>({E, (size_t) kDf2Q, ff})), ok);
    gs4_ = f((size_t) CR);
    amax4_ = f((size_t) CR);
#endif
    const int head_ld = w->head_fp4 ? w->head_fp4_rows : w->n_vocab;
    {
        size_t pf = 0, tk = 0;
        ws_need(d, head_ld, w->head_fp4 != nullptr, pf, tk);
        pf *= (size_t) CG;
        tk *= (size_t) CG;
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = ring_cells(d);
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kDf2Heads, kDf2HeadDim));

    logits_ = f((size_t) CD * (size_t) head_ld);
#if !defined(BASALT_HIP)
    hd_ = f((size_t) CD * E);
    head_gs_ = f((size_t) CD);
    head_act_ = dev(bp::fp4_dense::act_bytes(CD, kE), ok);
#endif
    g_ = f((size_t) CD * kDf2Rank);
    tail_lse_ = f((size_t) CD * 2);
    hq_ = dev(bk::native_q8_1_bytes(kE, CD), ok);
#if defined(BASALT_HIP)
    {
        const size_t top_b = std::max<size_t>(dflash2_top16_scratch_bytes(CD, w->n_vocab), 16);
        top_scr_ = tp2_alloc_uncached(top_b);
        if (!top_scr_) ok = false;
        else {
            (void) cudaMemset(top_scr_, 0, top_b);
            unc_allocs_.push_back(top_scr_);
        }
    }
#else
    top_scr_ = dev(dflash2_top16_scratch_bytes(CD, w->n_vocab), ok);
#endif
    cand_ = (int32_t*) dev((size_t) CD * 2 * kDf2TopK * 4, ok);

    meta_d_ = (int32_t*) dev((size_t) S_all * 2 * 4, ok);
    ids_d_ = (int32_t*) dev((size_t) S_all * kDf2Block * 4, ok);
    conf_d_ = f((size_t) S_all * kDf2Block);
    if (ok && cudaMallocHost((void**) &meta_h_, (size_t) S_all * 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);

    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batched DFlash 2 drafter";
        return false;
    }
    w_ = w;
    return true;
}

void Dflash2Batch::commit(Dflash2Hook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d,
                          int rows, void* stream) {
    if (!w_ || rows <= 0 || n_seg <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    dflash2_pack_tap_bf16(tap_, (int64_t) tap_rows_ * kE, rows, c_tap_bf16_, stream);
    wg::Call fc;
    fc.fmt = wg::Format::Q8;
    fc.K = kDf2Targets * kE;
    fc.m[0] = mat(w_->fc_p, kE, nullptr, c_raw_, kE);
    wg::gemm(fc, c_tap_bf16_, rows, ws_, stream);
    wg::norm_pack(c_raw_, w_->hidden_norm, d.rms_eps, kE, rows, c_act_, nullptr, stream);

    DsCommitSegs segs, segs0, segs1;
    segs.at_d = at_d;
    segs0.at_d = at_d;
    segs1.at_d = at_d;
    const int64_t cap = hooks[0]->cache_[0].cap;
    bool any_tp2 = false;
#if defined(BASALT_HIP)
    for (int i = 0; i < n_seg; ++i) any_tp2 = any_tp2 || hooks[i]->tp2_layers_;
#endif
    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        for (int i = 0; i < n_seg; ++i) {
            segs.k[i] = hooks[i]->cache_[(size_t) l].k;
            segs.v[i] = hooks[i]->cache_[(size_t) l].v;
#if defined(BASALT_HIP)
            if (hooks[i]->tp2_layers_) {
                segs0.k[i] = hooks[i]->dev0_tp2_cache_[(size_t) l].k;
                segs0.v[i] = hooks[i]->dev0_tp2_cache_[(size_t) l].v;
                segs1.k[i] = hooks[i]->peer_cache_[(size_t) l].k;
                segs1.v[i] = hooks[i]->peer_cache_[(size_t) l].v;
            } else {
                segs0.k[i] = segs0.v[i] = segs1.k[i] = segs1.v[i] = nullptr;
            }
#endif
        }
        wg::Call kv;
        kv.fmt = wg::Format::Nvfp4;
        kv.K = kE;
        kv.n = 2;
        kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, c_kb_, kDf2KV);
        kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, c_vb_, kDf2KV);
        wg::gemm(kv, c_act_, rows, ws_, stream);
#if defined(BASALT_HIP)
        if (any_tp2) {
            dflash2_kv_commit_tp2_batch(c_kb_, c_vb_, L.k_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, segs0,
                                        segs1, cap, stream);
        } else
#endif
        {
            dspark_kv_commit_batch(c_kb_, c_vb_, L.k_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, cap, stream);
        }
    }
}

void Dflash2Batch::stage_pass(int B, int n_max, Dflash2Hook* const* act, const int64_t* act_pos,
                              Dflash2Hook* peer_hk, bool use_peer, bool for_graph, void* stream) {
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const int blk = n_max + 1;
    const int R = B * blk;
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    // a block of the anchor and as many masks as drafts are wanted: its attention sees only these rows (the drafts then
    // differ from a whole block's); every slot's block runs in one pass, each product one launch over all its rows
    dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, blk, B, x_, stream);
    wg::norm_pack(x_, w.layer[0].attn_norm, d.rms_eps, kE, R, act_a_, xn_, stream);
    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w.layer[(size_t) l];
        const float* sc = L.fp4_scale;
#if defined(BASALT_HIP)
        dflash2_conv_gemm_pack(L.conv_a, sc + 7, w.conv_fp4, act_a_, xn_, L.base_a, blk, B, dyn_, kDf2Dyn,
                               act_conv_, ws_.partial, ws_.tickets, stream);
        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kDf2Q, sc + 0, q_, kDf2Q);
        qkv.m[1] = mat(L.wk, kDf2KV, sc + 1, kb_, kDf2KV);
        qkv.m[2] = mat(L.wv, kDf2KV, sc + 2, vb_, kDf2KV);
        wg::gemm(qkv, act_conv_, R, ws_, stream);
#else
        wg::Call ca;
        ca.fmt = wg::Format::Q8;
        ca.K = kE;
        ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
        wg::gemm(ca, act_a_, R, ws_, stream);
        dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_a, blk, B, act_a_, z_, stream);

        bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, stream);
        bp::fp4_dense::product(L.wq, sc + 0, kDf2Q, kE, a4_, gs4_, R, q_, kDf2Q, false, stream);
        bp::fp4_dense::product(L.wk, sc + 1, kDf2KV, kE, a4_, gs4_, R, kb_, kDf2KV, false, stream);
        bp::fp4_dense::product(L.wv, sc + 2, kDf2KV, kE, a4_, gs4_, R, vb_, kDf2KV, false, stream);
#endif

        DsBatchKv kv;
        bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
        int64_t max_cells = 0;
        const int64_t cap = act[0]->cache_[(size_t) l].cap;
        for (int c = 0; c < B; ++c) {
            const Dflash2Hook::Cache& cc = act[c]->cache_[(size_t) l];
            kv.k[c] = cc.k;
            kv.v[c] = cc.v;
            if (for_graph) {
                gsegs[c] = {cc.k, cc.v, 0, blk, blk, d.window, cc.cap, false, meta_d_ + 2 * c + 1};
            } else {
                const int64_t p0 = act_pos[c];
                int64_t win = d.window;
                bool block_win = false;
                window_range(d, p0, act[c]->lo_, win, block_win);
                const int64_t cells = p0 + blk - std::max<int64_t>(0, p0 - win + 1) + 64;
                max_cells = std::max(max_cells, std::min(att_cells_, cells));
                gsegs[c] = {cc.k, cc.v, p0, blk, p0 + blk, win, cc.cap, block_win, nullptr};
            }
        }
        dflash2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, blk, B, qr_,
                                    kv, cap, stream);
        const int base_sp = df2_attn_splits();
        const int batch_splits = base_sp > 0 ? std::max(1, base_sp / B) : (B >= 4 ? 1 : (B >= 2 ? 2 : 0));
#if defined(BASALT_HIP)
        bk::gqa_window_attn_segs(qr_, kDf2Heads, kDf2KvHeads, kDf2HeadDim, gsegs, B, att_scr_,
                                 for_graph ? att_cells_ : max_cells, nullptr, stream, true, batch_splits,
                                 static_cast<uint16_t*>(act_q_));
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kDf2Q;
        o.m[0] = mat(L.wo, kE, sc + 3, z_, kE);
        wg::gemm(o, act_q_, R, ws_, stream);
#else
        bk::gqa_window_attn_segs(qr_, kDf2Heads, kDf2KvHeads, kDf2HeadDim, gsegs, B, att_scr_,
                                 for_graph ? att_cells_ : max_cells, attn_, stream, true, batch_splits);
        bp::fp4_dense::quantize(attn_, R, kDf2Q, kDf2Q, a4_, gs4_, stream);
        bp::fp4_dense::product(L.wo, sc + 3, kE, kDf2Q, a4_, gs4_, R, z_, kE, false, stream);
#endif
        dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_a, blk, B, x_, L.post_norm, d.rms_eps, act_a_, xn_,
                                    stream);

#if defined(BASALT_HIP)
        dflash2_conv_gemm_pack(L.conv_f, sc + 8, w.conv_fp4, act_a_, xn_, L.base_f, blk, B, dyn_, kDf2Dyn,
                               act_conv_, ws_.partial, ws_.tickets, stream);
        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = act_h_;
        wg::gemm(gu, act_conv_, R, ws_, stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.m[0] = mat(L.down, kE, sc + 6, z_, kE);
        wg::gemm(dn, act_h_, R, ws_, stream);
#else
        wg::Call cf;
        cf.fmt = wg::Format::Q8;
        cf.K = kE;
        cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
        wg::gemm(cf, act_a_, R, ws_, stream);
        dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_f, blk, B, act_a_, z_, stream);

        bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, stream);
        bp::fp4_dense::swiglu(L.gate, L.up, sc + 4, sc + 5, d.n_ff, kE, a4_, gs4_, R, (uint16_t*) act_h_, d.n_ff,
                              stream, amax4_);
        bp::fp4_dense::quantize_amax((const uint16_t*) act_h_, amax4_, R, d.n_ff, d.n_ff, a4_, gs4_, stream);
        bp::fp4_dense::product(L.down, sc + 6, kE, d.n_ff, a4_, gs4_, R, z_, kE, false, stream);
#endif
        if (l + 1 < d.n_layers) {
            dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_,
                                        w.layer[(size_t) l + 1].attn_norm, d.rms_eps, act_a_, xn_, stream);
        } else {
            dflash2_conv2_add(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_, stream);
        }
    }

    // the head over the draft rows, as many slots a pass as its kHeadDrafts rows a slot hold
    const int head_slots = max_sessions_ * kHeadDrafts / n_max;
    for (int s0 = 0; s0 < B; s0 += head_slots) {
        const int cn = std::min(head_slots, B - s0);
        const int D_rows = cn * n_max;
        float* pass_x = x_ + (size_t) s0 * blk * kE;
#if defined(BASALT_HIP)
        if (use_peer && w.peer_ready() && peer_hk != nullptr) {
            dflash2_norm_draft_pack(pass_x, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, nullptr, stream,
                                    w.peer_scr_.act_unc, peer_hk->seq_0_sig_, peer_hk->seq_0_sig_ + 1,
                                    peer_hk->flag_0to1_, df2_sys_wb_enabled());
            {
                wg::Call hc;
                hc.fmt = wg::Format::Nvfp4;
                hc.K = kE;
                hc.m[0] = wg::Matrix{static_cast<const uint8_t*>(w.head_fp4), w.head_split_, w.head_fp4_scale,
                                     logits_, w.head_split_,
                                     static_cast<const uint8_t*>(w.head_fp4) + bk::nvfp4p::scale_offset(w.head_fp4_rows, kE)};
                wg::gemm(hc, act_a_, D_rows, ws_, stream);
            }
            wg::Call sc_call;
            sc_call.fmt = wg::Format::Bf16;
            sc_call.K = kE;
            sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, g_, kDf2Rank);
            wg::gemm(sc_call, act_a_, D_rows, ws_, stream);

            dflash2_top16_part(logits_, D_rows, w.head_split_, 0, w.head_total_chunks_, 0, d.logit_softcap, top_scr_, true,
                               stream, w.head_split_);
            dspark_p2p_wait(peer_hk->seq_0_wait_, peer_hk->flag_1to0_, stream);
            dflash2_top16_rescore(w.head, false, hq_, D_rows, w.n_vocab, d.logit_softcap, top_scr_, cand_, tail_lse_, stream);
        } else
#endif
        {
            (void) peer_hk;
            (void) use_peer;
#if defined(BASALT_HIP)
            dflash2_norm_draft_pack(pass_x, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, nullptr, stream);
            const int head_ld = w.head_fp4 ? w.head_fp4_rows : w.n_vocab;
            {
                wg::Call hc;
                hc.fmt = w.head_fp4 ? wg::Format::Nvfp4 : wg::Format::Q8;
                hc.K = kE;
                hc.m[0] = mat(w.head_fp4 ? w.head_fp4 : w.head, head_ld, w.head_fp4_scale, logits_, head_ld);
                wg::gemm(hc, act_a_, D_rows, ws_, stream);
            }
#else
            dflash2_norm_draft_pack(pass_x, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, hd_, stream);
            const int head_ld = w.head_fp4_rows;
            bp::fp4_dense::quantize(hd_, D_rows, kE, kE, head_act_, head_gs_, stream);
            bp::fp4_dense::product(w.head_fp4, w.head_fp4_scale, head_ld, kE, head_act_, head_gs_, D_rows, logits_,
                                   head_ld, false, stream);
#endif
            wg::Call sc_call;
            sc_call.fmt = wg::Format::Bf16;
            sc_call.K = kE;
            sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, g_, kDf2Rank);
            wg::gemm(sc_call, act_a_, D_rows, ws_, stream);

#if defined(BASALT_HIP)
            dflash2_top16(logits_, w.head, false, hq_, D_rows, w.n_vocab, d.logit_softcap, top_scr_, cand_, tail_lse_,
                          stream, head_ld);
#else
            dflash2_top16(logits_, w.head, true, hq_, D_rows, w.n_vocab, d.logit_softcap, top_scr_, cand_, tail_lse_,
                          stream, head_ld);
#endif
        }
        dflash2_select(meta_d_ + 2 * s0, 2, cand_, tail_lse_, g_, w.pred, w.succ, cn, n_max, d.logit_softcap,
                       ids_d_ + (size_t) s0 * kDf2Block, kDf2Block, conf_d_ + (size_t) s0 * kDf2Block, kDf2Block, stream);
    }
}

#if defined(BASALT_HIP)
void Dflash2Batch::stage_peer_head(int d_rows, Dflash2Hook* peer_hk, void* peer_stream) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    namespace wg = bk::wgemm;
    const size_t act_b = (size_t) d_rows * kE * sizeof(uint16_t);
    dspark_p2p_wait_copy(peer_hk->seq_1_wait_, peer_hk->flag_0to1_, w.peer_scr_.act_unc, w.peer_scr_.act_cached,
                         act_b, peer_stream);
    {
        wg::Call hc;
        hc.fmt = wg::Format::Nvfp4;
        hc.K = kE;
        hc.m[0] = wg::Matrix{static_cast<const uint8_t*>(w.peer_head_fp4_), w.head_fp4_rows1_, w.peer_head_fp4_scale_,
                             w.peer_scr_.logits, w.head_fp4_rows1_};
        wg::gemm(hc, w.peer_scr_.act_cached, d_rows, w.peer_scr_.ws, peer_stream);
    }
    dflash2_top16_part(w.peer_scr_.logits, d_rows, w.head_vocab1_, w.head_split_, w.head_total_chunks_, w.head_chunks0_,
                       d.logit_softcap, top_scr_, true, peer_stream, w.head_fp4_rows1_);
    const uint8_t* peer_tail = static_cast<const uint8_t*>(top_scr_) +
                               (size_t) d_rows * w.head_total_chunks_ * kDf2TopK * sizeof(float2) +
                               ((size_t) d_rows * w.head_total_chunks_ - 1) * sizeof(float2);
    dspark_p2p_signal_done(peer_tail, peer_hk->seq_1_sig_, peer_hk->flag_1to0_, peer_stream);
}
#endif

bool Dflash2Batch::pass_graph(int B, int n_max, Dflash2Hook* const* act, const int64_t* act_pos,
                              Dflash2Hook* peer_hk, bool use_peer, void* stream) {
    BatchGraphKey key;
    key.B = B;
    key.n_max = n_max;
    key.use_peer = use_peer;
    for (int c = 0; c < B; ++c) key.hooks[(size_t) c] = reinterpret_cast<uintptr_t>(act[c]);

    const cudaStream_t st = (cudaStream_t) stream;
    auto it = g_batch_.find(key);
    cudaGraphExec_t g = (it != g_batch_.end()) ? it->second : nullptr;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage_pass(B, n_max, act, act_pos, peer_hk, use_peer, true, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) (void) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt inkling2", "dflash2 batch: graph capture failed (%s); falling back",
                              cudaGetErrorString(ci));
            return false;
        }
        if (g_batch_.size() >= kMaxBatchGraphs && !g_batch_order_.empty()) {
            const BatchGraphKey& old_k = g_batch_order_.front();
            auto oit = g_batch_.find(old_k);
            if (oit != g_batch_.end()) {
                if (oit->second) (void) cudaGraphExecDestroy(oit->second);
                g_batch_.erase(oit);
            }
            g_batch_order_.erase(g_batch_order_.begin());
        }
        g_batch_[key] = g;
        g_batch_order_.push_back(key);
    }

#if defined(BASALT_HIP)
    const int head_slots = max_sessions_ * kHeadDrafts / n_max;
    std::vector<int> pass_rows;
    bool peer_launched_async = false;
    if (use_peer) {
        peer_dev_sync_ = peer_hk->peer_dev_;
        dev0_sync_ = peer_hk->dev0_;
        peer_stream_sync_ = peer_hk->peer_stream_;
        for (int s0 = 0; s0 < B; s0 += head_slots) {
            const int d_rows = std::min(head_slots, B - s0) * n_max;
            pass_rows.push_back(d_rows);
            if (!g_peer_head_[d_rows]) {
                (void) cudaSetDevice(peer_hk->peer_dev_);
                cudaGraph_t pg = nullptr;
                const cudaStream_t pst = (cudaStream_t) peer_hk->peer_stream_;
                cudaError_t pci = cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal);
                if (pci == cudaSuccess) {
                    try {
                        stage_peer_head(d_rows, peer_hk, peer_hk->peer_stream_);
                    } catch (...) {
                        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(pst, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                            cudaGraph_t dummy = nullptr;
                            (void) cudaStreamEndCapture(pst, &dummy);
                            if (dummy) (void) cudaGraphDestroy(dummy);
                        }
                        (void) cudaSetDevice(peer_hk->dev0_);
                        throw;
                    }
                    const cudaError_t pce = cudaStreamEndCapture(pst, &pg);
                    pci = pce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g_peer_head_[d_rows], pg, 0) : pce;
                    if (pg) (void) cudaGraphDestroy(pg);
                }
                if (pci != cudaSuccess) {
                    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(pst, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                        cudaGraph_t dummy = nullptr;
                        (void) cudaStreamEndCapture(pst, &dummy);
                        if (dummy) (void) cudaGraphDestroy(dummy);
                    }
                }
                (void) cudaSetDevice(peer_hk->dev0_);
                if (pci != cudaSuccess) {
                    (void) cudaGetLastError();
                    g_peer_head_[d_rows] = nullptr;
                    basalt::log::warn("basalt inkling2", "dflash2 batch: peer head graph failed (%s); falling back",
                                      cudaGetErrorString(pci));
                    return false;
                }
            }
        }
        if (pass_rows.size() == 1 && peer_hk->peer_launcher_) {
            peer_launched_async = peer_hk->peer_launcher_(peer_hk->peer_launcher_ctx_, peer_hk->peer_dev_,
                                                          peer_hk->peer_stream_, g_peer_head_[pass_rows[0]]);
        }
    }
#else
    (void) peer_hk;
#endif

    if (cudaGraphLaunch(g, st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(BASALT_HIP)
    if (use_peer && !peer_launched_async) {
        (void) cudaSetDevice(peer_hk->peer_dev_);
        cudaError_t le1 = cudaSuccess;
        for (int d_rows : pass_rows) {
            le1 = cudaGraphLaunch(g_peer_head_[d_rows], (cudaStream_t) peer_hk->peer_stream_);
            if (le1 != cudaSuccess) break;
        }
        (void) cudaSetDevice(peer_hk->dev0_);
        if (le1 != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
#endif
    return true;
}

model::Result Dflash2Batch::draft(Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                  int count, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (count <= 0) return {};
    if (count > max_sessions_) {
        for (int i = 0; i < count; ++i)
            if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }

    Dflash2Hook* act[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0;
    for (int i = 0; i < count; ++i) {
        Dflash2Hook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        const int ni = std::min(n[i], kDf2Drafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < hk.lo_ || pi + kDf2Block > hk.backed_cells()) continue;
        meta_h_[2 * B] = anchors[i];
        meta_h_[2 * B + 1] = (int32_t) pi;
        act[B] = &hk;
        act_n[B] = ni;
        act_pos[B] = pi;
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(meta_h_[0], act_pos[0], act_n[0], stream);

    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const cudaStream_t st = (cudaStream_t) stream;
    cudaMemcpyAsync(meta_d_, meta_h_, (size_t) B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    Dflash2Hook* peer_hk = hooks[0];
#if defined(BASALT_HIP)
    const bool use_peer = (peer_hk != nullptr && peer_hk->peer_ready());
    if (!stream || !df2_graphs_enabled()) graphs_ = false;
    peer_stream_sync_ = use_peer ? peer_hk->peer_stream_ : nullptr;
    peer_dev_sync_ = use_peer ? peer_hk->peer_dev_ : -1;
    dev0_sync_ = use_peer ? peer_hk->dev0_ : 0;
#else
    constexpr bool use_peer = false;
    if (!stream) graphs_ = false;
#endif

    try {
        bk::PdlScope pdl(true);
        int n_max = 1;
        bool any_block_win = false;
        for (int b = 0; b < B; ++b) {
            n_max = std::max(n_max, act_n[b]);
            int64_t win = d.window;
            bool bw = false;
            window_range(d, act_pos[b], act[b]->lo_, win, bw);
            if (bw) any_block_win = true;
        }
        if (any_block_win || !graphs_ || !pass_graph(B, n_max, act, act_pos, peer_hk, use_peer, stream)) {
#if defined(BASALT_HIP)
            if (use_peer) {
                const int head_slots = max_sessions_ * kHeadDrafts / n_max;
                (void) cudaSetDevice(peer_hk->peer_dev_);
                for (int s0 = 0; s0 < B; s0 += head_slots) {
                    stage_peer_head(std::min(head_slots, B - s0) * n_max, peer_hk, peer_hk->peer_stream_);
                }
                (void) cudaSetDevice(peer_hk->dev0_);
            }
#endif
            stage_pass(B, n_max, act, act_pos, peer_hk, use_peer, false, stream);
        }
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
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

model::Result Dflash2Batch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!synced_) {
        if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
            return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
#if defined(BASALT_HIP)
        if (peer_stream_sync_ != nullptr && peer_dev_sync_ >= 0) {
            (void) cudaSetDevice(peer_dev_sync_);
            const cudaError_t pe = cudaStreamSynchronize((cudaStream_t) peer_stream_sync_);
            (void) cudaSetDevice(dev0_sync_);
            if (pe != cudaSuccess) {
                synced_ = true;
                return {model::Status::Error, std::string("inkling2: dflash2 drafter peer: ") + cudaGetErrorString(pe)};
            }
        }
#endif
        synced_ = true;
    }
    const int lim = std::min(pending, max_n);
    const int32_t* si = ids_h_ + (size_t) slot * kDf2Block;
    const float* sc = conf_h_ + (size_t) slot * kDf2Block;
    for (int i = 0; i < lim; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
        ++n;
    }
    return {};
}

}  // namespace basalt::models::inkling2
