// src/models/inkling2/prompt.cpp - the prompt path of an Inkling 2 session. A read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward through the visits of walk.hpp over chunk-wide row buffers: the Q8_0
// projections and the experts are MMQ products on the int8 tensor cores (the experts grouped by expert and read in place),
// the router's scores and the loop controllers' products run on the tf32 tensor cores, the attention flash style over the
// caches (kernels/attn_prompt.cu), the rest are the decode forward's kernels over all the rows. A chunk leaves the caches as
// the decode forward leaves them: a full visit's cells, a sliding-window visit's ring (the chunk's keys are staged, then
// its last positions moved in) and the convolution rings' last kConvRing positions.
#include "models/inkling2/prompt.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#if defined(BASALT_HIP)
#include "basalt/models/inkling2/tp2_comm.hpp"
#include "basalt/prefill/q8_0_hip.hpp"
#endif
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;
namespace mxfp8 = basalt::prefill::mxfp8;

constexpr int kChunk = kPromptChunk;       // rows of one chunk forward
#if defined(BASALT_HIP)
constexpr int kPpMaxChunk = kChunk / 2;    // max rows per PP2 micro-chunk (2 slots fit inside R=kChunk)
static_assert(kChunk % 2 == 0 && 2 * kPpMaxChunk <= kChunk, "PP2 2-slot role buffers fit within kChunk");
#endif
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeMxfp8 = 46;
constexpr int kOut = kHeads * kHeadDim;    // the attention output's width
constexpr uint64_t kMmqSpare = 32ull << 20;   // MMQ's stream-k fixup pool

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T> T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

// The chunk-wide buffers. The arena holds the attention's buffers, then (over them, once they are spent) the experts':
// msg, mix, pair, hid and nrm keep their places into the MLP's input, the experts' rows start at the arena's base.
struct Bufs {
    float* role[kBufs] = {};
    float* resid = nullptr;
    float *msg = nullptr, *mix = nullptr, *pair = nullptr, *hid = nullptr, *nrm = nullptr;
    float *yq = nullptr, *yk = nullptr, *yv = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *attn = nullptr, *o = nullptr;
    void* xq = nullptr;          // the experts' q8_1 rows (their input, then H)
    void *a4h = nullptr, *a4x = nullptr;   // NVFP4 experts (inside xq): H's FP4 tiles, the input's FP4 token planes
    float *gsh = nullptr, *gsx = nullptr;  // their token scales
    int32_t *tile_off = nullptr, *blk_off = nullptr;
    float *gu = nullptr, *h = nullptr, *moe = nullptr;   // gu also holds the experts' outputs, h the sum
#if defined(BASALT_HIP)
    float* msg_all = nullptr;
    float* inv_dest = nullptr;
    float* inv_msg = nullptr;
    float* msg_w = nullptr;
    uint16_t* xh_qkv = nullptr;
    uint32_t* ex_owner = nullptr;
#endif
    void* xqd = nullptr;         // a dense product's q8_1 rows
    float* rlog = nullptr;
    float* rw = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr;
    void* sort_scr = nullptr;
    void *k_stage = nullptr, *v_stage = nullptr;
    int32_t *pos = nullptr, *tokd = nullptr, *ident = nullptr, *dbounds = nullptr;
};

void carve(Carve& c, Bufs& b, const Geometry& g, int kv_heads = kKvHeads) {
    const size_t E = (size_t) g.n_embd, R = kChunk, P = R * (size_t) g.n_used;
    const size_t heads = (size_t) kv_heads * 3;
    const size_t out_dim = heads * kHeadDim;
    const size_t proj_q = heads * (kHeadDim * 2 + kRel + 1);
    const size_t proj_kv = (size_t) kv_heads * (kHeadDim + kConv);
    for (float*& p : b.role) p = c.take<float>(R * E);
    b.resid = c.take<float>(R * E);
    // the attention's buffers
    const size_t arena = c.at;
    b.msg = c.take<float>(R * E);
#if defined(BASALT_HIP)
    b.msg_all = c.take<float>(4 * R * E);
    b.inv_dest = c.take<float>(3 * R);
    b.inv_msg = c.take<float>(4 * R);
    b.msg_w = c.take<float>(8 * R);
#endif
    b.mix = c.take<float>(3 * R * E);
    b.pair = c.take<float>(2 * R * E);
#if defined(BASALT_HIP)
    b.hid = c.take<float>(3 * R * (size_t) g.gate_rank);
#else
    b.hid = c.take<float>(R * (size_t) g.gate_rank);
#endif
    b.nrm = c.take<float>(3 * R * E);
    b.yq = c.take<float>(R * proj_q);
    b.yk = c.take<float>(R * proj_kv);
    b.yv = c.take<float>(R * proj_kv);
    b.q = c.take<float>(R * out_dim);
    b.r = c.take<float>(R * heads * kRel);
    b.sink = c.take<float>(R * heads);
    b.attn = c.take<float>(R * out_dim);
    b.o = c.take<float>(R * E);
    const size_t end_a = c.at;
    // the experts' buffers, from the arena's base: the MLP's input (mix, its controller, nrm) is read before any is written
    Carve x = c;
    x.at = arena;
    const size_t xq_bytes = std::max({mmq::q8_bytes((int64_t) P, (int64_t) E), mxfp8::act_bytes((int64_t) R, (int64_t) E),
                                      mxfp8::act_bytes((int64_t) P, (int64_t) g.n_ff_exp)});
    b.xq = x.take<uint8_t>(xq_bytes);
    b.gu = x.take<float>(P * 2 * (size_t) g.n_ff_exp);
    b.h = x.take<float>(P * (size_t) g.n_ff_exp);
    b.moe = b.h;
    // the NVFP4 experts' FP4 planes take xq's place (an NVFP4 layer has no q8_1 rows)
    const size_t a4h = fp4::a4_bytes((int64_t) P, 2 * g.n_ff_exp, (int) g.n_expert), a4x = fp4::token_bytes((int64_t) R, 2 * (int64_t) E);
    if (a4h + 256 + a4x > xq_bytes) throw std::logic_error("inkling2 prompt: the FP4 planes outgrow xq");
    b.a4h = b.xq;
    b.a4x = b.xq ? (uint8_t*) b.xq + ((a4h + 255) & ~(size_t) 255) : nullptr;
    // the experts' input rows are rounded from nrm while it is read, so they end before it
    if (c.base && (uint8_t*) b.xq + xq_bytes > (uint8_t*) b.nrm)
        throw std::logic_error("inkling2 prompt: the experts' input rows overlap the MLP's normed rows");
    c.at = std::max(end_a, x.at);
#if defined(BASALT_HIP)
    const size_t full_out_dim = (size_t) kHeads * kHeadDim;
    const size_t min_xqd_pp = (size_t) kPpMaxChunk * std::max<size_t>(E, full_out_dim) * sizeof(uint16_t);
    b.xqd = c.take<uint8_t>(std::max<size_t>(
        std::max<size_t>(mmq::q8_bytes((int64_t) R, std::max<int64_t>((int64_t) E, (int64_t) out_dim)),
                         (size_t) R * std::max<size_t>(E, out_dim) * sizeof(uint16_t)),
        min_xqd_pp));
    b.xh_qkv = c.take<uint16_t>(3 * R * E);
    b.ex_owner = c.take<uint32_t>(16);
#else
    b.xqd = c.take<uint8_t>(mmq::q8_bytes((int64_t) R, std::max<int64_t>((int64_t) E, (int64_t) out_dim)));
#endif
    b.rlog = c.take<float>(R * (size_t) g.n_expert);
    b.rw = c.take<float>(P);
    b.ids = c.take<int32_t>(P);
    b.bounds = c.take<int32_t>((size_t) g.n_expert + 1);
    b.tok = c.take<int32_t>(P);
    b.dst = c.take<int32_t>(P);
    b.exp = c.take<int32_t>(P);
    b.sort_scr = c.take<uint8_t>(moe_sort_scratch((int) P, g.n_expert));
    const size_t stage = (size_t) kv_heads * R * kHeadDim * 2;   // fp16 at most
    b.k_stage = c.take<uint8_t>(stage);
    b.v_stage = c.take<uint8_t>(stage);
    b.pos = c.take<int32_t>(R);
    b.tokd = c.take<int32_t>(R);
    b.ident = c.take<int32_t>(P);
    b.dbounds = c.take<int32_t>(2);
    b.gsh = c.take<float>(fp4::scale_count((int64_t) P, (int) g.n_expert));
    b.gsx = c.take<float>(R);
    b.tile_off = c.take<int32_t>((size_t) g.n_expert + 1);
    b.blk_off = c.take<int32_t>((size_t) g.n_expert + 1);
}

class Prompt final : public PromptRunner {
public:
#if defined(BASALT_HIP)
    Prompt(InklingModel& m, const std::vector<VisitCache>& vc, DsparkHook& ds, cudaStream_t s, Tp2Comm* comm,
           cudaStream_t peer_s, const std::vector<VisitCache>* peer_vc)
        : m_(m),
          g_(m.geo()),
          vc_(&vc),
          ds_(&ds),
          stream_(s),
          tp2_(m.tp2() && comm && peer_s && peer_vc),
          dev0_(m.device()),
          dev1_(m.peer_device()),
          comm_(comm),
          peer_stream_(peer_s),
          peer_vc_(peer_vc) {
        if (const char* e = std::getenv("BASALT_TP2_PREFILL_AR")) {
            const std::string m(e);
            if (m == "fp32") ar_mode_ = Tp2Comm::PrefillArMode::Fp32;
            else if (m == "fp16") ar_mode_ = Tp2Comm::PrefillArMode::Fp16;
            else ar_mode_ = Tp2Comm::PrefillArMode::Q8;
        } else if (const char* e = std::getenv("BASALT_TP2_PREFILL_FP16")) {
            ar_mode_ = (e[0] == '0' && e[1] == '\0') ? Tp2Comm::PrefillArMode::Fp32
                                                     : Tp2Comm::PrefillArMode::Fp16;
        } else {
            ar_mode_ = Tp2Comm::PrefillArMode::Q8;
        }
        if (const char* e = std::getenv("BASALT_FP4_PREFILL_FP8")) {
            fp4_prefill_fp8_ = !(e[0] == '0' && e[1] == '\0');
        } else {
            fp4_prefill_fp8_ = true;
        }
        if (const char* e = std::getenv("BASALT_Q8_PREFILL_I8")) {
            q8_prefill_i8_ = (e[0] == '1' && e[1] == '\0');
        } else {
            q8_prefill_i8_ = false;
        }
        if (const char* e = std::getenv("BASALT_Q8_PREFILL_FP8")) {
            const std::string m(e);
            if (m == "0") {
                q8_prefill_fp8_proj_ = false;
                q8_prefill_fp8_out_ = false;
            } else if (m == "proj") {
                q8_prefill_fp8_proj_ = true;
                q8_prefill_fp8_out_ = false;
            } else if (m == "out") {
                q8_prefill_fp8_proj_ = false;
                q8_prefill_fp8_out_ = true;
            } else {
                q8_prefill_fp8_proj_ = true;
                q8_prefill_fp8_out_ = true;
            }
        } else {
            q8_prefill_fp8_proj_ = true;
            q8_prefill_fp8_out_ = true;
        }
        if (const char* e = std::getenv("BASALT_Q8_MOE_FP8")) {
            q8_moe_fp8_ = !(e[0] == '0' && e[1] == '\0');
        } else {
            q8_moe_fp8_ = true;
        }
        if (const char* e = std::getenv("BASALT_FP8_ROUTER")) {
            fp8_router_ = (e[0] == '1' && e[1] == '\0');
        } else {
            fp8_router_ = false;
        }
        if (const char* e = std::getenv("BASALT_TP2_PREFILL_PP2")) {
            pp2_want_ = !(e[0] == '0' && e[1] == '\0');
        } else {
            pp2_want_ = true;
        }
        if (const char* e = std::getenv("BASALT_PP2_CUT")) {
            pp_cut_cfg_ = std::atoi(e);
        }
        if (const char* e = std::getenv("BASALT_PP2_EDGE")) {
            const int v = std::atoi(e);
            if (v <= 0) pp_edge_ = 0;
            else pp_edge_ = std::clamp((v + 63) & ~63, 128, kPpMaxChunk);
        }
        if (const char* e = std::getenv("BASALT_PP2_MID")) {
            const int v = std::atoi(e);
            if (v > 0) pp_mid_ = std::clamp((v + 63) & ~63, 256, kPpMaxChunk);
        }
        if (const char* e = std::getenv("BASALT_PP2_TAPER")) {
            const int v = std::atoi(e);
            pp_taper_ = std::clamp(v, 0, 40);
        }
        if (const char* e = std::getenv("BASALT_PP2_MIN_TOKENS")) {
            const int v = std::atoi(e);
            if (v > 0) pp_min_tokens_ = std::max(2, v);
        }
        if (const char* e = std::getenv("BASALT_PROMPT_PROFILE")) {
            prof_level_ = std::atoi(e);
            prof_on_ = (prof_level_ > 0);
        }
    }
#else
    Prompt(InklingModel& m, const std::vector<VisitCache>& vc, DsparkHook& ds, cudaStream_t s)
        : m_(m), g_(m.geo()), vc_(&vc), ds_(&ds), stream_(s), dev0_(m.device()) {}
#endif
    ~Prompt() override {
        cudaSetDevice(dev0_);
        if (stream_) cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
        if (p2p_s0_) cudaStreamSynchronize(p2p_s0_);
        if (ds_stream_) cudaStreamSynchronize(ds_stream_);
        if (tp2_) {
            cudaSetDevice(dev1_);
            if (peer_stream_) cudaStreamSynchronize(peer_stream_);
            if (p2p_s1_) cudaStreamSynchronize(p2p_s1_);
            cudaSetDevice(dev0_);
        }
#endif
        for (cudaEvent_t& e : done_)
            if (e) cudaEventDestroy(e);
        if (mem_) cudaFree(mem_);
#if defined(BASALT_HIP)
        for (cudaEvent_t& e : ev_s0_done_)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t& e : ev_act_sent_)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t& e : ev_ds_done_)
            if (e) cudaEventDestroy(e);
        for (auto& slot : ev_live_ready_)
            for (cudaEvent_t& e : slot)
                if (e) cudaEventDestroy(e);
        for (auto& slot : prof_ev0_)
            for (cudaEvent_t& e : slot)
                if (e) cudaEventDestroy(e);
        if (prof_bkt_ev0_) cudaEventDestroy(prof_bkt_ev0_);
        if (prof_bkt_ev1_) cudaEventDestroy(prof_bkt_ev1_);
        if (prof_sync_ev0_) cudaEventDestroy(prof_sync_ev0_);
        if (p2p_s0_) cudaStreamDestroy(p2p_s0_);
        if (ds_stream_) cudaStreamDestroy(ds_stream_);
        for (void* p : pp_allocs0_)
            if (p) cudaFree(p);
        if (tp2_) {
            cudaSetDevice(dev1_);
            for (cudaEvent_t& e : done_peer_)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : ev_s1_done_)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : ev_s1_mid_)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : ev_tap_sent_)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : ev_prog_s1_)
                if (e) cudaEventDestroy(e);
            for (auto& slot : prof_ev1_)
                for (cudaEvent_t& e : slot)
                    if (e) cudaEventDestroy(e);
            if (prof_sync_ev1_) cudaEventDestroy(prof_sync_ev1_);
            if (prof_bkt_ev1_0_) cudaEventDestroy(prof_bkt_ev1_0_);
            if (prof_bkt_ev1_1_) cudaEventDestroy(prof_bkt_ev1_1_);
            if (p2p_s1_) cudaStreamDestroy(p2p_s1_);
            for (void* p : pp_allocs1_)
                if (p) cudaFree(p);
            mmq1_.reset();
            if (mem1_) cudaFree(mem1_);
            cudaSetDevice(dev0_);
        }
#endif
    }

    bool init(std::string& err) {
        if (!walk(g_, walk_, err)) return false;
        const int kv_heads = tp2_ ? kKvHeads / 2 : kKvHeads;
        Carve c;
        carve(c, b_, g_, kv_heads);
        cudaSetDevice(dev0_);
        if (cudaMalloc(&mem_, c.at) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the prompt path (" + std::to_string(c.at >> 20) + " MiB)";
            return false;
        }
        c = Carve{};
        c.base = static_cast<uint8_t*>(mem_);
        carve(c, b_, g_, kv_heads);
        for (cudaEvent_t& e : done_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt path's events";
                return false;
            }
        mmq::iota(b_.ident, (int64_t) kChunk * g_.n_used, stream_);
        // the products' tiles
        const int E = g_.n_embd, F = g_.n_ff_exp;
        const auto ready = [&](int type, int64_t rows) {
            if (!mmq::fits(type, rows)) {
                err = "the prompt path's MMQ has no tile for type " + std::to_string(type) + " at " + std::to_string(rows) + " rows";
                return false;
            }
            mmq::load(type, rows);
            return true;
        };
        const int proj_q = kv_heads * 3 * (kHeadDim * 2 + kRel + 1);
        const int proj_kv = kv_heads * (kHeadDim + kConv);
        if (!ready(8, proj_q) || !ready(8, proj_kv) || !ready(8, E)) return false;
        for (int l = 0; l < g_.n_layers; ++l) {
            const LayerWeights& w = m_.layer(l);
            if (w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) continue;
            if (!ready(w.gu_type, 2 * (int64_t) F) || !ready(w.d_type, E)) return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the prompt path's setup failed";
            return false;
        }
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            Carve c1;
            carve(c1, b1_, g_, kv_heads);
            if (cudaMalloc(&mem1_, c1.at) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(dev0_);
                err = "out of peer device memory for the prompt path (" + std::to_string(c1.at >> 20) + " MiB)";
                return false;
            }
            c1 = Carve{};
            c1.base = static_cast<uint8_t*>(mem1_);
            carve(c1, b1_, g_, kv_heads);
            for (cudaEvent_t& e : done_peer_)
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    cudaSetDevice(dev0_);
                    err = "cannot create the peer prompt path's events";
                    return false;
                }
            mmq1_ = std::make_unique<mmq::Context>();
            mmq::iota(b1_.ident, (int64_t) kChunk * g_.n_used, peer_stream_);
            if (cudaStreamSynchronize(peer_stream_) != cudaSuccess) {
                cudaSetDevice(dev0_);
                err = "the peer prompt path's setup failed";
                return false;
            }
            cudaSetDevice(dev0_);
        }
        if (tp2_ && m_.tp2_asym_experts()) {
            uint32_t asym_owner[16] = {};
            const int n0 = m_.tp2_n0_experts();
            for (int e = std::max(0, n0); e < g_.n_expert && e < 512; ++e) {
                asym_owner[e >> 5] |= (1u << (e & 31));
            }
            cudaSetDevice(dev0_);
            if (cudaMemcpyAsync(b_.ex_owner, asym_owner, sizeof(asym_owner), cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess) {
                err = "cannot initialize asymmetric EP2 owner mask";
                return false;
            }
            cudaSetDevice(dev1_);
            if (cudaMemcpyAsync(b1_.ex_owner, asym_owner, sizeof(asym_owner), cudaMemcpyHostToDevice, peer_stream_) !=
                    cudaSuccess ||
                cudaStreamSynchronize(peer_stream_) != cudaSuccess) {
                cudaSetDevice(dev0_);
                err = "cannot initialize peer asymmetric EP2 owner mask";
                return false;
            }
            cudaSetDevice(dev0_);
        }
        if (prof_on_) {
            cudaSetDevice(dev0_);
            cudaEventCreate(&prof_bkt_ev0_);
            cudaEventCreate(&prof_bkt_ev1_);
            cudaEventCreate(&prof_sync_ev0_);
            for (int c = 0; c < kProfMaxChunks; ++c)
                for (cudaEvent_t& e : prof_ev0_[c]) cudaEventCreate(&e);
            if (tp2_) {
                cudaSetDevice(dev1_);
                cudaEventCreate(&prof_sync_ev1_);
                cudaEventCreate(&prof_bkt_ev1_0_);
                cudaEventCreate(&prof_bkt_ev1_1_);
                for (int c = 0; c < kProfMaxChunks; ++c)
                    for (cudaEvent_t& e : prof_ev1_[c]) cudaEventCreate(&e);
                cudaSetDevice(dev0_);
            }
        }
#endif
        return true;
    }

    void prepare() override {
#if defined(BASALT_HIP)
        if (tp2_ && !pp_init_tried_) {
            pp_init_tried_ = true;
            pp_init();
        }
#endif
    }

    void rebind(const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                Tp2Comm* comm = nullptr, void* peer_stream = nullptr,
                const std::vector<VisitCache>* peer_caches = nullptr) override {
        vc_ = &caches;
        ds_ = &dspark;
        stream_ = static_cast<cudaStream_t>(stream);
#if defined(BASALT_HIP)
        if (tp2_) {
            if (comm) comm_ = comm;
            if (peer_stream) peer_stream_ = static_cast<cudaStream_t>(peer_stream);
            if (peer_caches) peer_vc_ = peer_caches;
        }
#else
        (void) comm;
        (void) peer_stream;
        (void) peer_caches;
#endif
    }

    model::Result read(const model::PrefillRequest& r, std::vector<int32_t>& hist) override {
        return run(r.tokens, nullptr, r.n_tokens, r.pos, r, hist, 0);
    }

    model::Result read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist) override {
        model::PrefillRequest r;
        r.n_tokens = n;
        r.pos = pos;
        return run(nullptr, rows, n, pos, r, hist, pad);
    }

private:
    float* buf(Buf x) const { return b_.role[(int) x]; }
    float* buf(const Bufs& b, Buf x) const { return b.role[(int) x]; }

    // `n` rows (tokens, or host embedding rows) in chunks of about equal size; one chunk stays queued ahead of the host,
    // which reports a chunk once the card has run it.
    model::Result run(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r,
                      std::vector<int32_t>& hist, int32_t pad) {
#if defined(BASALT_HIP)
        if (pp2_ && n >= pp_min_tokens_) {
            return run_pp2(tokens, emb, n, pos, r, hist, pad);
        }
#endif
        const int chunks = (n + kChunk - 1) / kChunk;
        const int per = (n + chunks - 1) / chunks;
        std::string err;
        int reported = 0, k = 0;
        for (int t0 = 0; t0 < n; t0 += per, ++k) {
            if (r.stop && r.stop()) break;
            const int rows = std::min(per, n - t0);
            if (!chunk(tokens ? tokens + t0 : nullptr, emb ? emb + (size_t) t0 * g_.n_embd : nullptr, rows, pos + t0,
                       pos + n, err))
                return {model::Status::Error, "inkling2: " + err};
            ds_->note(pos + t0, rows);
            if (tokens) hist.insert(hist.end(), tokens + t0, tokens + t0 + rows);
            else hist.insert(hist.end(), (size_t) rows, pad);
            cudaEventRecord(done_[k % 2], stream_);
#if defined(BASALT_HIP)
            if (tp2_) {
                cudaSetDevice(dev1_);
                cudaEventRecord(done_peer_[k % 2], peer_stream_);
                cudaSetDevice(dev0_);
            }
#endif
            if (k > 0) {   // the chunk before this one has run
                cudaEventSynchronize(done_[(k - 1) % 2]);
#if defined(BASALT_HIP)
                if (tp2_) {
                    cudaSetDevice(dev1_);
                    cudaEventSynchronize(done_peer_[(k - 1) % 2]);
                    cudaSetDevice(dev0_);
                }
#endif
                if (r.progress) r.progress(reported);
            }
            reported = t0 + rows;
        }
        const cudaError_t e0 = cudaStreamSynchronize(stream_);
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            e1 = cudaStreamSynchronize(peer_stream_);
            cudaSetDevice(dev0_);
        }
#endif
        if (e0 != cudaSuccess || e1 != cudaSuccess) return {model::Status::Error, "inkling2: the prompt failed"};
        if (r.progress && reported > 0) r.progress(reported);
        return {};
    }

    // One chunk of `rows` rows at pos0..: the embedding, the visits, the caches.
    bool chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int64_t prompt_end, std::string& err) {
        const int E = g_.n_embd;
        cudaSetDevice(dev0_);
        prompt_rows(b_.pos, pos0, rows, b_.dbounds, stream_);
        float* x0 = buf(Buf::X0);
        if (emb) {
            cudaMemcpyAsync(x0, emb, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_);
        } else {
            cudaMemcpyAsync(b_.tokd, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_);
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, b_.tokd, rows, E, b_.mix, stream_);
            bk::rms_norm_rows(b_.mix, m_.embed_norm(), rows, E, g_.rms_eps, x0, stream_);
        }
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            prompt_rows(b1_.pos, pos0, rows, b1_.dbounds, peer_stream_);
            float* x1 = buf(b1_, Buf::X0);
            if (emb) {
                cudaMemcpyAsync(x1, emb, (size_t) rows * E * 4, cudaMemcpyHostToDevice, peer_stream_);
            } else {
                cudaMemcpyAsync(b1_.tokd, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, peer_stream_);
                bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, b1_.tokd, rows, E, b1_.mix, peer_stream_);
                bk::rms_norm_rows(b1_.mix, m_.embed_norm_peer(), rows, E, g_.rms_eps, x1, peer_stream_);
            }
            cudaSetDevice(dev0_);
        }
#endif
        for (const Step& s : walk_.steps) {
            if (const int k = ds_->slot_of_visit(s.visit); k >= 0)   // the drafter's features: the visit's input rows
                cudaMemcpyAsync(ds_->tap(k), buf(s.hid), (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
            layer(s, rows, pos0);
        }
        if (ds_->on()) {   // and every row's final normed state, then the rows' context keys and values
            MixStates st;
            for (int i = 0; i < walk_.n_blocks; ++i) st.s[st.n++] = buf(walk_.blocks[i]);
            st.s[st.n++] = buf(walk_.final_hid);
            attnres_mix(st, m_.output_query(), 1, rows, 1e-6f, b_.mix, (int64_t) rows * E, stream_);
            bk::rms_norm_rows(b_.mix, m_.output_norm(), rows, E, g_.rms_eps, ds_->tap(kDsTargets - 1), stream_);
#if defined(BASALT_HIP)
            if (ds_->is_dflash2()) {
                DsparkHook::PromptScratch ps;
                ps.mix = b_.mix;
                ps.kb = b_.yk;
                ps.vb = b_.yv;
                ps.xq = b_.xqd;
                ps.pos3 = reinterpret_cast<int32_t*>(b_.rlog);
                ps.bounds = b_.dbounds;
                ps.ident = b_.ident;
                ds_->commit_prompt(b_.pos, rows, mmq_, ps, stream_, pos0, prompt_end);
            } else {
                ds_->commit_prompt(b_.pos, pos0, rows, 0, prompt_end, stream_);
            }
#else
            (void) prompt_end;
            ds_->commit(b_.pos, rows, stream_);
#endif
        }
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

    // x (rows of `cols` values) as MMQ's q8_1 rows for products of `type`
    void quant(const Bufs& b, const float* x, int cols, int rows, int type, cudaStream_t s) {
        mmq::quantize(x, nullptr, b.xqd, type, cols, cols, rows, s);
    }
    // y[rows][n_out] = W x for the rows quant() rounded: one Q8_0 matrix [n_out][cols] at w
    void product(const Bufs& b, mmq::Context& ctx, const uint8_t* w, int n_out, int cols, int rows, float* y, cudaStream_t s) {
        mmq::Product p;
        p.w = w;
        p.type = 8;
        p.w_rows = n_out;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
        p.n = 1;
        p.xq = b.xqd;
        p.bounds = b.dbounds;
        p.ids = b.ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = y;
        p.ld_dst = n_out;
        ctx.run(p, s);
    }

    // A loop controller over the chunk: out = blend(dest, msg) of stream `st` (out may be dest).
    void controller(const Bufs& b, const LayerWeights& w, int st, const float* dest, const float* msg, int rows, float* out,
                    cudaStream_t s) {
        const int E = g_.n_embd, rank = g_.gate_rank;
        ctrl_pair_norm(dest, msg, rows, b.pair, s);
        bk::bf16_rows_dot(b.pair, w.ctrl_down[st], b.hid, rows, rank, 2 * E, s);
        bk::bf16_rows_dot(b.hid, w.ctrl_gf[st], b.pair, rows, 2 * E, rank, s);
        ctrl_blend(dest, msg, b.pair, rows, out, s);
    }

    // The previous pass's message of stream `j` into msg (the same bits as the decode forward's four at once).
    void message(const Bufs& b, const Step& s, const LayerWeights& w, int j, int rows, cudaStream_t strm) {
        MixStates st;
        st.s[st.n++] = buf(b, s.bank[0]);
        st.s[st.n++] = buf(b, s.bank[1]);
        attnres_mix(st, w.msg_query + (size_t) j * g_.n_embd, 1, rows, 1e-6f, b.msg, (int64_t) rows * g_.n_embd, strm);
    }

    void layer(const Step& s, int rows, int64_t pos0) {
        const Visit& v = g_.visits[(size_t) s.visit];
        const int l = v.layer;
#if defined(BASALT_HIP)
        if (tp2_) {
            const LayerWeights& w0 = m_.layer(l);
            const LayerWeights& w1 = m_.peer_layer(l);
            const VisitCache& c0 = (*vc_)[(size_t) v.slot];
            const VisitCache& c1 = (*peer_vc_)[(size_t) v.slot];
            const int kvh = kKvHeads / 2;
            cudaSetDevice(dev0_);
            layer_phase_a(b_, mmq_, w0, c0, s, l, rows, pos0, kvh, stream_);
            cudaSetDevice(dev1_);
            layer_phase_a(b1_, *mmq1_, w1, c1, s, l, rows, pos0, kvh, peer_stream_);
            if (ar_mode_ == Tp2Comm::PrefillArMode::Fp32) {
                comm_->allreduce_prefill(b_.o, b1_.o, rows * g_.n_embd, stream_, peer_stream_, false);
                cudaSetDevice(dev0_);
                layer_phase_b(b_, mmq_, w0, c0, s, l, rows, 0, stream_);
                cudaSetDevice(dev1_);
                layer_phase_b(b1_, *mmq1_, w1, c1, s, l, rows, 1, peer_stream_);
                comm_->allreduce_prefill(b_.moe, b1_.moe, rows * g_.n_embd, stream_, peer_stream_, false);
                cudaSetDevice(dev0_);
                post_conv(b_.moe, b_.pos, w0.ffn_post_conv, c0.m_ring, b_.resid, rows, buf(b_, s.out), stream_);
                cudaSetDevice(dev1_);
                post_conv(b1_.moe, b1_.pos, w1.ffn_post_conv, c1.m_ring, b1_.resid, rows, buf(b1_, s.out), peer_stream_);
            } else {
                const bool boundary = g_.boundary(l);
                const float* add0 = boundary ? nullptr : buf(b_, s.hid);
                const float* add1 = boundary ? nullptr : buf(b1_, s.hid);
                comm_->allreduce_prefill_postconv(
                    b_.o, b1_.o, b_.pos, b1_.pos, w0.attn_post_conv, w1.attn_post_conv, c0.a_ring, c1.a_ring,
                    add0, add1, rows, b_.resid, b1_.resid, stream_, peer_stream_, ar_mode_);
                cudaSetDevice(dev0_);
                layer_phase_b(b_, mmq_, w0, c0, s, l, rows, 0, stream_, true, true);
                cudaSetDevice(dev1_);
                layer_phase_b(b1_, *mmq1_, w1, c1, s, l, rows, 1, peer_stream_, true, true);
                const bool use_owner = m_.tp2_replicated_experts() || m_.tp2_asym_experts();
                const uint32_t* owner0 = use_owner ? b_.ex_owner : nullptr;
                const uint32_t* owner1 = use_owner ? b1_.ex_owner : nullptr;
                comm_->allreduce_prefill_moe_postconv(
                    b_.gu, b1_.gu, b_.rw, b1_.rw, b_.ids, b1_.ids, owner0, owner1, rows, g_.n_used,
                    b_.pos, b1_.pos, w0.ffn_post_conv, w1.ffn_post_conv, c0.m_ring, c1.m_ring,
                    b_.resid, b1_.resid, buf(b_, s.out), buf(b1_, s.out), stream_, peer_stream_, ar_mode_,
                    is_fp4_fp8_layer(w0) || is_q8_fp16out_layer(w0) || is_mxfp8_fp16out_layer(w0));
            }
            cudaSetDevice(dev0_);
            return;
        }
#endif
        const LayerWeights& w = m_.layer(l);
        const VisitCache& c = (*vc_)[(size_t) v.slot];
        layer_phase_a(b_, mmq_, w, c, s, l, rows, pos0, kKvHeads, stream_);
        layer_phase_b(b_, mmq_, w, c, s, l, rows, -1, stream_);
        post_conv(b_.moe, b_.pos, w.ffn_post_conv, c.m_ring, b_.resid, rows, buf(b_, s.out), stream_);
    }

#if defined(BASALT_HIP)
    float* pp_buf(const Bufs& b, Buf role, int slot_idx) const {
        return b.role[(int) role] + (size_t) slot_idx * (size_t) kPpMaxChunk * (size_t) g_.n_embd;
    }

    int32_t* pp_pos(const Bufs& b, int slot_idx) const {
        return b.pos + (size_t) slot_idx * (size_t) kPpMaxChunk;
    }

    void pp_init() {
        if (!tp2_ || !pp2_want_ || !m_.pp2_prefill_ready() || g_.n_embd != kWidth || walk_.steps.size() < 2) return;
        const int total_steps = (int) walk_.steps.size();
        const int def_cut = (total_steps == 48) ? 25 : (total_steps / 2);
        pp_cut_ = std::clamp(pp_cut_cfg_ > 0 ? pp_cut_cfg_ : def_cut, 1, total_steps - 1);

        // Dynamically determine live Buf roles read by Stage 1 before being overwritten by Stage 1.
        std::array<bool, kBufs> written{};
        std::array<bool, kBufs> live{};
        auto mark_read = [&](Buf b) {
            if (!written[(int) b]) live[(int) b] = true;
        };
        for (int si = pp_cut_; si < total_steps; ++si) {
            const Step& s = walk_.steps[(size_t) si];
            mark_read(s.hid);
            for (int i = 0; i < s.n_blocks; ++i) mark_read(s.blocks[i]);
            if (s.msgs) {
                mark_read(s.bank[0]);
                mark_read(s.bank[1]);
            }
            written[(int) s.out] = true;
        }
        mark_read(walk_.final_hid);
        for (int i = 0; i < walk_.n_blocks; ++i) mark_read(walk_.blocks[i]);
        live[(int) Buf::X0] = false;  // GPU 1 embeds X0 locally in parallel with Stage 0.
        pp_live_bufs_.clear();
        pp_is_live_.fill(false);
        for (int i = 0; i < kBufs; ++i)
            if (live[(size_t) i]) {
                pp_is_live_[(size_t) i] = true;
                pp_live_bufs_.push_back(static_cast<Buf>(i));
            }
        pp_live_last_si_.fill(-1);
        for (int si = 0; si < pp_cut_; ++si) {
            pp_live_last_si_[(int) walk_.steps[(size_t) si].out] = si;
        }

        // Identify visit slots owned by Stage 0 vs Stage 1 (note: walk slots in Inkling2 are unique per visit!).
        const int num_slots = (int) vc_->size();
        pp_slot_stage0_.assign((size_t) num_slots, false);
        pp_slot_stage1_.assign((size_t) num_slots, false);
        pp_s1_slot_last_si_.assign((size_t) num_slots, -1);
        for (int si = 0; si < total_steps; ++si) {
            const Visit& v = g_.visits[(size_t) walk_.steps[(size_t) si].visit];
            if (si < pp_cut_) {
                pp_slot_stage0_[(size_t) v.slot] = true;
            } else {
                pp_slot_stage1_[(size_t) v.slot] = true;
                pp_s1_slot_last_si_[(size_t) v.slot] = si;
            }
        }
        for (int slot = 0; slot < num_slots; ++slot) {
            if (pp_slot_stage0_[(size_t) slot] && pp_slot_stage1_[(size_t) slot]) {
                return;  // Should never happen in walk, fall back cleanly to TP2 if a slot spans both stages.
            }
        }

        // Record which DSpark tap slots are captured in Stage 1 (plus kDsTargets - 1 which is always Stage 1 output).
        pp_s1_ds_slots_.clear();
        if (ds_->on()) {
            for (int si = pp_cut_; si < total_steps; ++si) {
                const int dk = ds_->slot_of_visit(walk_.steps[(size_t) si].visit);
                if (dk >= 0) pp_s1_ds_slots_.push_back(dk);
            }
            pp_s1_ds_slots_.push_back(kDsTargets - 1);
        }

        const size_t elem = m_.cache_fp8() ? 1 : 2;
        const size_t half_kvh = kKvHeads / 2;
        uint64_t need0 = 0, need1 = 0;
        for (int slot = 0; slot < num_slots; ++slot) {
            const VisitCache& c = (*vc_)[(size_t) slot];
            const uint64_t kv_bytes = (uint64_t) c.cap * half_kvh * kHeadDim * elem;
            const uint64_t ring_bytes = (uint64_t) kConvRing * half_kvh * kHeadDim * sizeof(float);
            const uint64_t tot = 2ull * (kv_bytes + ring_bytes);
            if (pp_slot_stage0_[(size_t) slot]) need0 += tot;
            if (pp_slot_stage1_[(size_t) slot]) need1 += tot;
        }
        const size_t tap_bytes = (size_t) kPpMaxChunk * (size_t) g_.n_embd * sizeof(float);
        need1 += (uint64_t) pp_s1_ds_slots_.size() * 2ull * tap_bytes;

        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        cudaSetDevice(dev0_);
        cudaMemGetInfo(&f0, &t0);
        cudaSetDevice(dev1_);
        cudaMemGetInfo(&f1, &t1);
        cudaSetDevice(dev0_);
        if (f0 < need0 + m_.vision_room() + (512ull << 20) || f1 < need1 + (512ull << 20)) {
            basalt::log::warn("basalt inkling2", "PP2 prefill disabled: insufficient VRAM headroom for split-KV shadows");
            return;
        }

        bool ok = true;
        cudaSetDevice(dev0_);
        if (cudaStreamCreateWithFlags(&p2p_s0_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ds_stream_, cudaStreamNonBlocking) != cudaSuccess)
            ok = false;
        for (int s = 0; s < 2 && ok; ++s) {
            if (cudaEventCreateWithFlags(&ev_s0_done_[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_act_sent_[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_ds_done_[s], cudaEventDisableTiming) != cudaSuccess)
                ok = false;
            for (int b = 0; b < kBufs && ok; ++b) {
                if (cudaEventCreateWithFlags(&ev_live_ready_[s][b], cudaEventDisableTiming) != cudaSuccess) ok = false;
            }
        }
        pp_vc0_.assign((size_t) num_slots, VisitCache{});
        auto alloc0 = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            cudaMemset(p, 0, bytes);
            pp_allocs0_.push_back(p);
            return p;
        };
        pp_ds_pos_[0] = static_cast<int32_t*>(alloc0((size_t) kPpMaxChunk * sizeof(int32_t)));
        pp_ds_pos_[1] = static_cast<int32_t*>(alloc0((size_t) kPpMaxChunk * sizeof(int32_t)));
        pp_ds_dbounds_ = static_cast<int32_t*>(alloc0(2u * sizeof(int32_t)));
        for (int slot = 0; slot < num_slots && ok; ++slot) {
            if (!pp_slot_stage0_[(size_t) slot]) continue;
            const VisitCache& c = (*vc_)[(size_t) slot];
            VisitCache& sc = pp_vc0_[(size_t) slot];
            sc.cap = c.cap;
            sc.ring = c.ring;
            const size_t kv_bytes = (size_t) c.cap * half_kvh * kHeadDim * elem;
            const size_t ring_bytes = (size_t) kConvRing * half_kvh * kHeadDim * sizeof(float);
            sc.k = alloc0(kv_bytes);
            sc.v = alloc0(kv_bytes);
            sc.k_ring = static_cast<float*>(alloc0(ring_bytes));
            sc.v_ring = static_cast<float*>(alloc0(ring_bytes));
        }

        cudaSetDevice(dev1_);
        if (ok && cudaStreamCreateWithFlags(&p2p_s1_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        for (int s = 0; s < 2 && ok; ++s) {
            if (cudaEventCreateWithFlags(&ev_s1_done_[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_tap_sent_[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_s1_mid_[s], cudaEventDisableTiming) != cudaSuccess)
                ok = false;
        }
        for (int p = 0; p < 4 && ok; ++p) {
            if (cudaEventCreateWithFlags(&ev_prog_s1_[p], cudaEventDisableTiming) != cudaSuccess) ok = false;
        }
        pp_vc1_.assign((size_t) num_slots, VisitCache{});
        auto alloc1 = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            cudaMemset(p, 0, bytes);
            pp_allocs1_.push_back(p);
            return p;
        };
        for (int slot = 0; slot < num_slots && ok; ++slot) {
            if (!pp_slot_stage1_[(size_t) slot]) continue;
            const VisitCache& c = (*peer_vc_)[(size_t) slot];
            VisitCache& sc = pp_vc1_[(size_t) slot];
            sc.cap = c.cap;
            sc.ring = c.ring;
            const size_t kv_bytes = (size_t) c.cap * half_kvh * kHeadDim * elem;
            const size_t ring_bytes = (size_t) kConvRing * half_kvh * kHeadDim * sizeof(float);
            sc.k = alloc1(kv_bytes);
            sc.v = alloc1(kv_bytes);
            sc.k_ring = static_cast<float*>(alloc1(ring_bytes));
            sc.v_ring = static_cast<float*>(alloc1(ring_bytes));
        }
        for (int s = 0; s < 2 && ok; ++s) {
            for (int dk : pp_s1_ds_slots_) {
                pp_ds_s1_tmp_[s][(size_t) dk] = static_cast<float*>(alloc1(tap_bytes));
                if (!ok) break;
            }
        }
        cudaSetDevice(dev0_);
        if (!ok) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt inkling2", "PP2 prefill disabled: allocation failure; using TP2 fallback");
            return;
        }
        pp2_ = true;
        basalt::log::info("basalt inkling2",
                          "PP2 prefill ready: cut=%d/%d (live=%zu bufs), edge=%d, mid=%d, taper=%d, shadows=%.1f+%.1f MiB",
                          pp_cut_, total_steps, pp_live_bufs_.size(), pp_edge_, pp_mid_, pp_taper_,
                          (double) need0 / (double) (1ull << 20), (double) need1 / (double) (1ull << 20));
    }

    std::vector<int> build_pp2_chunks(int n) const {
        std::vector<int> out;
        if (n <= 0) return out;
        if (n == 1) {
            out.push_back(1);
            return out;
        }
        if (pp_edge_ <= 0) {
            const int target = std::clamp(pp_mid_, 256, kPpMaxChunk);
            const int n_chunks = std::max(2, (n + target - 1) / target);
            int rem = n;
            if (pp_taper_ > 0 && n_chunks >= 3) {
                double rem_w = (double) n_chunks;
                for (int i = 0; i < n_chunks; ++i) {
                    const int left = n_chunks - i;
                    const double wi = 1.0 + (pp_taper_ * 0.01) * (1.0 - 2.0 * (double) i / (double) (n_chunks - 1));
                    int sz = 0;
                    if (left > 1) {
                        const int raw = (int) std::llround((double) rem * (wi / rem_w));
                        const int min_sz = std::min(256, std::max(64, rem - (left - 1) * 64));
                        const int max_sz = std::min(kPpMaxChunk, rem - (left - 1) * 64);
                        if (max_sz < min_sz) {
                            sz = std::min(kPpMaxChunk, (rem + left - 1) / left);
                        } else {
                            sz = std::clamp((raw + 32) & ~63, min_sz, max_sz);
                        }
                    } else {
                        sz = std::min(kPpMaxChunk, rem);
                    }
                    out.push_back(sz);
                    rem -= sz;
                    rem_w -= wi;
                }
            } else {
                for (int i = 0; i < n_chunks; ++i) {
                    const int left = n_chunks - i;
                    int sz = (rem + left - 1) / left;
                    if (left > 1 && sz > 128) {
                        sz = std::clamp((sz + 63) & ~63, 64, std::min(kPpMaxChunk, rem - (left - 1)));
                    } else {
                        sz = std::min(kPpMaxChunk, std::min(sz, rem - (left - 1)));
                    }
                    out.push_back(sz);
                    rem -= sz;
                }
            }
            while (rem > 0) {
                const int take = std::min(kPpMaxChunk, rem);
                out.push_back(take);
                rem -= take;
            }
            return out;
        }
        const int edge = std::min(pp_edge_, n / 2);
        if (n <= 2 * pp_edge_) {
            const int target = std::max(256, std::min(pp_mid_, (n + 1) / 2));
            const int n_chunks = std::max(2, (n + target - 1) / target);
            int rem = n;
            for (int i = 0; i < n_chunks; ++i) {
                const int left = n_chunks - i;
                int sz = (rem + left - 1) / left;
                if (left > 1 && sz > 128) sz = std::min(kPpMaxChunk, (sz + 63) & ~63);
                sz = std::min(sz, rem - (left - 1));
                out.push_back(sz);
                rem -= sz;
            }
            return out;
        }
        const int mid_total = n - 2 * edge;
        const int n_mid = std::max(1, (mid_total + pp_mid_ - 1) / pp_mid_);
        out.push_back(edge);
        int rem = mid_total;
        for (int i = 0; i < n_mid; ++i) {
            const int left = n_mid - i;
            int sz = (rem + left - 1) / left;
            if (left > 1) sz = std::clamp((sz + 63) & ~63, 64, std::min(kPpMaxChunk, rem - (left - 1)));
            else sz = std::min(kPpMaxChunk, rem);
            if (sz > kPpMaxChunk) sz = kPpMaxChunk;
            out.push_back(sz);
            rem -= sz;
        }
        if (rem > 0) {
            // In case rounding left extra tokens above kPpMaxChunk in last mid block
            while (rem > 0) {
                const int take = std::min(kPpMaxChunk, rem);
                out.push_back(take);
                rem -= take;
            }
        }
        out.push_back(edge);
        return out;
    }

    void pp_copy_wrapped_swa(void* dst_base, int dst_dev, const void* src_base, int src_dev, int64_t cap, int64_t end_pos,
                             int64_t count, size_t cell_bytes, cudaStream_t s) {
        if (count <= 0) return;
        const int64_t take = std::min(count, cap);
        const int64_t first = end_pos - take;
        const int64_t mod_first = first % cap;
        const int64_t first_part = std::min(take, cap - mod_first);
        if (first_part > 0) {
            hipMemcpyPeerAsync(static_cast<uint8_t*>(dst_base) + (size_t) mod_first * cell_bytes, dst_dev,
                               static_cast<const uint8_t*>(src_base) + (size_t) mod_first * cell_bytes, src_dev,
                               (size_t) first_part * cell_bytes, s);
        }
        const int64_t rem = take - first_part;
        if (rem > 0) {
            hipMemcpyPeerAsync(dst_base, dst_dev, src_base, src_dev, (size_t) rem * cell_bytes, s);
        }
    }

    void pp_sync_in(int64_t pos) {
        if (pos <= 0) return;
        const size_t elem = m_.cache_fp8() ? 1 : 2;
        const size_t half_kvh = kKvHeads / 2;
        const size_t cell_bytes = half_kvh * kHeadDim * elem;
        const size_t kv_ring_bytes = (size_t) kConvRing * half_kvh * kHeadDim * sizeof(float);
        const int num_slots = (int) vc_->size();

        cudaSetDevice(dev0_);
        cudaStreamSynchronize(stream_);
        cudaSetDevice(dev1_);
        cudaStreamSynchronize(peer_stream_);

        cudaSetDevice(dev0_);
        for (int slot = 0; slot < num_slots; ++slot) {
            if (!pp_slot_stage0_[(size_t) slot]) continue;
            const VisitCache& peer_c = (*peer_vc_)[(size_t) slot];
            const VisitCache& sh = pp_vc0_[(size_t) slot];
            if (peer_c.ring) {
                const int64_t swa_keep = std::min<int64_t>(pos, (int64_t) g_.window + 16);
                pp_copy_wrapped_swa(sh.k, dev0_, peer_c.k, dev1_, sh.cap, pos, swa_keep, cell_bytes, p2p_s0_);
                pp_copy_wrapped_swa(sh.v, dev0_, peer_c.v, dev1_, sh.cap, pos, swa_keep, cell_bytes, p2p_s0_);
            } else {
                const size_t full_bytes = (size_t) pos * cell_bytes;
                hipMemcpyPeerAsync(sh.k, dev0_, peer_c.k, dev1_, full_bytes, p2p_s0_);
                hipMemcpyPeerAsync(sh.v, dev0_, peer_c.v, dev1_, full_bytes, p2p_s0_);
            }
            hipMemcpyPeerAsync(sh.k_ring, dev0_, peer_c.k_ring, dev1_, kv_ring_bytes, p2p_s0_);
            hipMemcpyPeerAsync(sh.v_ring, dev0_, peer_c.v_ring, dev1_, kv_ring_bytes, p2p_s0_);
        }

        cudaSetDevice(dev1_);
        for (int slot = 0; slot < num_slots; ++slot) {
            if (!pp_slot_stage1_[(size_t) slot]) continue;
            const VisitCache& local_c = (*vc_)[(size_t) slot];
            const VisitCache& sh = pp_vc1_[(size_t) slot];
            if (local_c.ring) {
                const int64_t swa_keep = std::min<int64_t>(pos, (int64_t) g_.window + 16);
                pp_copy_wrapped_swa(sh.k, dev1_, local_c.k, dev0_, sh.cap, pos, swa_keep, cell_bytes, p2p_s1_);
                pp_copy_wrapped_swa(sh.v, dev1_, local_c.v, dev0_, sh.cap, pos, swa_keep, cell_bytes, p2p_s1_);
            } else {
                const size_t full_bytes = (size_t) pos * cell_bytes;
                hipMemcpyPeerAsync(sh.k, dev1_, local_c.k, dev0_, full_bytes, p2p_s1_);
                hipMemcpyPeerAsync(sh.v, dev1_, local_c.v, dev0_, full_bytes, p2p_s1_);
            }
            hipMemcpyPeerAsync(sh.k_ring, dev1_, local_c.k_ring, dev0_, kv_ring_bytes, p2p_s1_);
            hipMemcpyPeerAsync(sh.v_ring, dev1_, local_c.v_ring, dev0_, kv_ring_bytes, p2p_s1_);
        }
        cudaSetDevice(dev0_);
        cudaStreamSynchronize(p2p_s0_);
        cudaSetDevice(dev1_);
        cudaStreamSynchronize(p2p_s1_);
        cudaSetDevice(dev0_);
    }

    void pp_push_s1_slots_range(int si_lo, int si_hi, int64_t end_pos, int64_t swa_keep,
                                size_t cell_bytes, size_t kv_ring_bytes, size_t am_ring_bytes) {
        const int num_slots = (int) vc_->size();
        for (int slot = 0; slot < num_slots; ++slot) {
            if (!pp_slot_stage1_[(size_t) slot]) continue;
            const int last_si = pp_s1_slot_last_si_[(size_t) slot];
            if (last_si < si_lo || last_si > si_hi) continue;
            const VisitCache& peer_c = (*peer_vc_)[(size_t) slot];
            const VisitCache& local_c = (*vc_)[(size_t) slot];
            const VisitCache& sh = pp_vc1_[(size_t) slot];
            if (sh.ring) {
                pp_copy_wrapped_swa(local_c.k, dev0_, sh.k, dev1_, sh.cap, end_pos, swa_keep, cell_bytes, p2p_s1_);
                pp_copy_wrapped_swa(local_c.v, dev0_, sh.v, dev1_, sh.cap, end_pos, swa_keep, cell_bytes, p2p_s1_);
            }
            hipMemcpyPeerAsync(local_c.k_ring, dev0_, sh.k_ring, dev1_, kv_ring_bytes, p2p_s1_);
            hipMemcpyPeerAsync(local_c.v_ring, dev0_, sh.v_ring, dev1_, kv_ring_bytes, p2p_s1_);
            hipMemcpyPeerAsync(local_c.a_ring, dev0_, peer_c.a_ring, dev1_, am_ring_bytes, p2p_s1_);
            hipMemcpyPeerAsync(local_c.m_ring, dev0_, peer_c.m_ring, dev1_, am_ring_bytes, p2p_s1_);
        }
    }

    void pp_sync_out(int64_t pos, int done_rows, cudaEvent_t last_s0, cudaEvent_t last_s1, int s1_synced_through = -1) {
        if (done_rows <= 0) return;
        const int64_t end_pos = pos + done_rows;
        const size_t elem = m_.cache_fp8() ? 1 : 2;
        const size_t half_kvh = kKvHeads / 2;
        const size_t cell_bytes = half_kvh * kHeadDim * elem;
        const size_t kv_ring_bytes = (size_t) kConvRing * half_kvh * kHeadDim * sizeof(float);
        const size_t am_ring_bytes = (size_t) kConvRing * (size_t) g_.n_embd * sizeof(float);
        const int64_t swa_keep = std::min<int64_t>(end_pos, (int64_t) g_.window + kDecodeRows);
        const int num_slots = (int) vc_->size();

        cudaSetDevice(dev0_);
        if (last_s0) cudaStreamWaitEvent(p2p_s0_, last_s0, 0);
        for (int slot = 0; slot < num_slots; ++slot) {
            if (!pp_slot_stage0_[(size_t) slot]) continue;
            const VisitCache& peer_c = (*peer_vc_)[(size_t) slot];
            const VisitCache& local_c = (*vc_)[(size_t) slot];
            const VisitCache& sh = pp_vc0_[(size_t) slot];
            if (sh.ring) {
                pp_copy_wrapped_swa(peer_c.k, dev1_, sh.k, dev0_, sh.cap, end_pos, swa_keep, cell_bytes, p2p_s0_);
                pp_copy_wrapped_swa(peer_c.v, dev1_, sh.v, dev0_, sh.cap, end_pos, swa_keep, cell_bytes, p2p_s0_);
            }
            hipMemcpyPeerAsync(peer_c.k_ring, dev1_, sh.k_ring, dev0_, kv_ring_bytes, p2p_s0_);
            hipMemcpyPeerAsync(peer_c.v_ring, dev1_, sh.v_ring, dev0_, kv_ring_bytes, p2p_s0_);
            hipMemcpyPeerAsync(peer_c.a_ring, dev1_, local_c.a_ring, dev0_, am_ring_bytes, p2p_s0_);
            hipMemcpyPeerAsync(peer_c.m_ring, dev1_, local_c.m_ring, dev0_, am_ring_bytes, p2p_s0_);
        }

        cudaSetDevice(dev1_);
        if (last_s1) cudaStreamWaitEvent(p2p_s1_, last_s1, 0);
        pp_push_s1_slots_range(s1_synced_through + 1, (int) walk_.steps.size(), end_pos, swa_keep, cell_bytes,
                               kv_ring_bytes, am_ring_bytes);
        cudaSetDevice(dev0_);
    }

    void layer_pp2_visit(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w_src, const VisitCache& vc_lo,
                         const VisitCache& vc_hi, float* a_ring, float* m_ring, const Step& s, int l, int rows,
                         int64_t pos0, int slot_idx, cudaStream_t stream, int prof_dev, int prof_chunk) {
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const int kv_heads = kKvHeads;
        const int heads = kv_heads * 3;
        const int out_dim = heads * kHeadDim;
        const int proj_q = heads * (kHeadDim * 2 + kRel + 1);
        const int proj_kv = kv_heads * (kHeadDim + kConv);
        const int row_k = proj_q;
        const int row_v = proj_q + proj_kv;

        LayerWeights w = w_src;
        w.proj_fp8 = w_src.proj_fp8_full;
        w.proj_fp8_scale = w_src.proj_fp8_scale_full;
        w.out_fp8 = w_src.out_fp8_full;
        w.out_fp8_scale = w_src.out_fp8_scale_full;
        w.q_clip = w_src.q_clip_full;
        w.r_clip = w_src.r_clip_full;
        w.k_conv = w_src.k_conv_full;
        w.v_conv = w_src.v_conv_full;

        const float* hid = pp_buf(b, s.hid, slot_idx);
        const float* blocks[kMaxMix];
        for (int i = 0; i < s.n_blocks; ++i) blocks[i] = pp_buf(b, s.blocks[i], slot_idx);
        int32_t* pos_ptr = pp_pos(b, slot_idx);

        const int num_slots = (int) vc_->size();
        const int prof_idx = prof_chunk;
        const bool rec_buckets = prof_on_ && prof_level_ >= 2 && prof_idx == prof_target_chunk_;
        auto btick = [&](int bkt, double& dst_ms) { (void) bkt; (void) dst_ms; };
        (void) btick;

        // Helper macro-like lambda for optional per-bucket CUDA event timing on the target mid chunk
        cudaEvent_t b_start = nullptr, b_end = nullptr;
        auto mark0 = [&]() {
            if (rec_buckets) cudaEventRecord((prof_dev == 0) ? prof_bkt_ev0_ : prof_bkt_ev1_0_, stream);
        };
        auto mark1 = [&](int bkt_id) {
            if (rec_buckets) {
                cudaEvent_t e0 = (prof_dev == 0) ? prof_bkt_ev0_ : prof_bkt_ev1_0_;
                cudaEvent_t e1 = (prof_dev == 0) ? prof_bkt_ev1_ : prof_bkt_ev1_1_;
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (prof_dev == 0) prof_s0_bkts_[(size_t) bkt_id] += ms;
                else prof_s1_bkts_[(size_t) bkt_id] += ms;
                cudaEventRecord(e0, stream);
            }
        };
        (void) num_slots;
        (void) b_start;
        (void) b_end;

        const size_t xf_stride = (RE + 255u) & ~static_cast<size_t>(255u);
        const size_t xsd_stride = ((size_t) rows + 63u) & ~static_cast<size_t>(63u);
        uint8_t* xf0 = reinterpret_cast<uint8_t*>(b.xh_qkv);
        uint8_t* xf1 = xf0 + xf_stride;
        uint8_t* xf2 = xf0 + 2 * xf_stride;
        float* xsd0 = reinterpret_cast<float*>(xf0 + 3 * xf_stride);
        float* xsd1 = xsd0 + xsd_stride;
        float* xsd2 = xsd0 + 2 * xsd_stride;

        mark0();
        if (s.msgs) {
            MixStates st;
            for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
            st.s[st.n++] = hid;
            const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm,
                                  full ? w.v_norm : w.attn_norm};
            msg_mix_weights_s3(pp_buf(b, s.bank[0], slot_idx), pp_buf(b, s.bank[1], slot_idx), w.msg_query, rows, 1e-6f,
                               b.msg_w, (int64_t) rows, b.inv_msg, (int64_t) rows, b.msg, stream);
            attnres_mix_inv(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest,
                            (int64_t) rows, stream);
            const float* in_d[3];
            for (int j = 0; j < 3; ++j) in_d[j] = b.mix + (full ? j : 0) * RE;
            ctrl_down_3stream_wmma(in_d[0], in_d[1], in_d[2], !full, pp_buf(b, s.bank[0], slot_idx),
                                   pp_buf(b, s.bank[1], slot_idx), b.inv_dest, (int64_t) rows, b.msg_w,
                                   (int64_t) rows, b.inv_msg, (int64_t) rows, w.ctrl_down[0], w.ctrl_down[1],
                                   w.ctrl_down[2], b.hid, (int64_t) rows * g_.gate_rank, rows, g_.gate_rank, stream);
            ctrl_up_blend_norm_3stream_fp8(b.hid, (int64_t) rows * g_.gate_rank, w.ctrl_gf[0], w.ctrl_gf[1],
                                           w.ctrl_gf[2], in_d[0], in_d[1], in_d[2], !full,
                                           pp_buf(b, s.bank[0], slot_idx), pp_buf(b, s.bank[1], slot_idx), b.msg_w,
                                           (int64_t) rows, wn[0], wn[1], wn[2], g_.rms_eps, xf0, (int64_t) xf_stride,
                                           xsd0, (int64_t) xsd_stride, rows, g_.gate_rank, stream);
            mark1(0);  // mix_ctrl
            if (row_k == proj_q && row_v == proj_q + proj_kv) {
                prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                 b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
            } else {
                prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                prefill::q8hip::gemm_fp8(xf1, xsd1, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k, b.yk,
                                         rows, proj_kv, E, stream);
                prefill::q8hip::gemm_fp8(xf2, xsd2, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v, b.yv,
                                         rows, proj_kv, E, stream);
            }
        } else if (!w.attn_query) {
            if (!full) {
                rms_norm_to_fp8(hid, w.attn_norm, rows, g_.rms_eps, xf0, xsd0, nullptr, stream);
                mark1(0);  // mix_ctrl
                if (row_k == proj_q && row_v == proj_q + proj_kv) {
                    prefill::q8hip::gemm_qkv_split_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, b.yk, b.yv, rows,
                                                       proj_q, proj_kv, proj_kv, E, stream);
                } else {
                    prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                    prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                             b.yk, rows, proj_kv, E, stream);
                    prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                             b.yv, rows, proj_kv, E, stream);
                }
            } else {
                const float* wn[3] = {w.q_norm, w.k_norm, w.v_norm};
                for (int j = 0; j < 3; ++j)
                    rms_norm_to_fp8(hid, wn[j], rows, g_.rms_eps, xf0 + (size_t) j * xf_stride,
                                    xsd0 + (size_t) j * xsd_stride, nullptr, stream);
                mark1(0);  // mix_ctrl
                if (row_k == proj_q && row_v == proj_q + proj_kv) {
                    prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                     b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                } else {
                    prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                    prefill::q8hip::gemm_fp8(xf1, xsd1, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                             b.yk, rows, proj_kv, E, stream);
                    prefill::q8hip::gemm_fp8(xf2, xsd2, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                             b.yv, rows, proj_kv, E, stream);
                }
            }
        } else {
            MixStates st;
            for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
            st.s[st.n++] = hid;
            attnres_mix_norm_fp8(st, w.attn_query, full ? 3 : 1, full ? w.q_norm : w.attn_norm, w.k_norm, w.v_norm, rows,
                                 g_.rms_eps, xf0, (int64_t) xf_stride, xsd0, (int64_t) xsd_stride, nullptr, stream);
            mark1(0);  // mix_ctrl
            if (!full && row_k == proj_q && row_v == proj_q + proj_kv) {
                prefill::q8hip::gemm_qkv_split_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, b.yk, b.yv, rows,
                                                   proj_q, proj_kv, proj_kv, E, stream);
            } else if (full && row_k == proj_q && row_v == proj_q + proj_kv) {
                prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale, b.yq,
                                                 b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
            } else {
                prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                prefill::q8hip::gemm_fp8(full ? xf1 : xf0, full ? xsd1 : xsd0, w.proj_fp8 + (size_t) row_k * E,
                                         w.proj_fp8_scale + row_k, b.yk, rows, proj_kv, E, stream);
                prefill::q8hip::gemm_fp8(full ? xf2 : xf0, full ? xsd2 : xsd0, w.proj_fp8 + (size_t) row_v * E,
                                         w.proj_fp8_scale + row_v, b.yv, rows, proj_kv, E, stream);
            }
        }
        mark1(1);  // qkv_gemm

        const bool fp8_kv = m_.cache_fp8();
        const size_t half_kvh = kv_heads / 2;
        const size_t stage_half = (size_t) kPpMaxChunk * half_kvh * kHeadDim * (fp8_kv ? 1 : 2);
        AttnPrep ap;
        ap.yq = b.yq;
        ap.yk = b.yk;
        ap.yv = b.yv;
        ap.ldq = proj_q;
        ap.ldk = proj_kv;
        ap.ldv = proj_kv;
        ap.kv_heads = kv_heads;
        ap.pos = pos_ptr;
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
        ap.k_ring = vc_lo.k_ring;
        ap.v_ring = vc_lo.v_ring;
        ap.k_ring_hi = vc_hi.k_ring;
        ap.v_ring_hi = vc_hi.v_ring;
        ap.k_cache = vc_lo.ring ? b.k_stage : vc_lo.k;
        ap.v_cache = vc_lo.ring ? b.v_stage : vc_lo.v;
        ap.k_cache_hi = vc_lo.ring ? (static_cast<uint8_t*>(b.k_stage) + stage_half) : vc_hi.k;
        ap.v_cache_hi = vc_lo.ring ? (static_cast<uint8_t*>(b.v_stage) + stage_half) : vc_hi.v;
        ap.cap = vc_lo.ring ? kPpMaxChunk : vc_lo.cap;
        ap.fp8 = fp8_kv;
        ap.q = b.q;
        ap.r = b.r;
        ap.sink = b.sink;
        attn_prepare(ap, rows, stream);
        mark1(2);  // attn_prep

        AttnPromptArgs aa;
        aa.q = b.q;
        aa.r = b.r;
        aa.sink = b.sink;
        aa.rel_table = w.rel_table;
        aa.pos0 = pos0;
        aa.k_cache = vc_lo.k;
        aa.v_cache = vc_lo.v;
        aa.k_cache_hi = vc_hi.k;
        aa.v_cache_hi = vc_hi.v;
        aa.cap = vc_lo.cap;
        aa.k_chunk = ap.k_cache;
        aa.v_chunk = ap.v_cache;
        aa.k_chunk_hi = ap.k_cache_hi;
        aa.v_chunk_hi = ap.v_cache_hi;
        aa.chunk_cap = ap.cap;
        aa.fp8 = fp8_kv;
        aa.window = vc_lo.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.kv_heads = kv_heads;
        attention_prompt(aa, rows, b.attn, stream);

        if (vc_lo.ring) {
            const int elem = fp8_kv ? 1 : 2;
            stage_to_ring(b.k_stage, b.v_stage, kPpMaxChunk, vc_lo.k, vc_lo.v, vc_lo.cap, pos0, rows, g_.window, elem,
                          stream, (int) half_kvh);
            stage_to_ring(static_cast<const uint8_t*>(b.k_stage) + stage_half,
                          static_cast<const uint8_t*>(b.v_stage) + stage_half, kPpMaxChunk, vc_hi.k, vc_hi.v, vc_hi.cap,
                          pos0, rows, g_.window, elem, stream, (int) half_kvh);
        }
        mark1(3);  // attn_prompt

        uint8_t* o_fp8 = reinterpret_cast<uint8_t*>(b.xqd);
        float* o_scale = reinterpret_cast<float*>(o_fp8 + (((size_t) rows * out_dim + 255u) & ~static_cast<size_t>(255u)));
        attn_gate_to_fp8(b.attn, b.yq, rows, o_fp8, o_scale, stream, kv_heads);
        prefill::q8hip::gemm_fp8(o_fp8, o_scale, w.out_fp8, w.out_fp8_scale, b.o, rows, E, out_dim, stream);
        mark1(4);  // gate_o

        const bool boundary = g_.boundary(l);
        post_conv(b.o, pos_ptr, w.attn_post_conv, a_ring, boundary ? nullptr : hid, rows, b.resid, stream);
        mark1(5);  // post_conv_a

        MixStates fst;
        for (int i = 0; i < s.n_blocks; ++i) fst.s[fst.n++] = blocks[i];
        if (boundary) fst.s[fst.n++] = hid;
        fst.s[fst.n++] = b.resid;

        const bool use_fp4_fp8 = is_fp4_fp8_layer(w);
        const bool use_moe_fp8 = use_fp4_fp8 || is_q8_fp8_layer(w);
        bool router_fp8_ready = false;
        if (use_moe_fp8) {
            uint8_t* fx_fp8 = reinterpret_cast<uint8_t*>(b.xh_qkv);
            float* fx_scale = reinterpret_cast<float*>(fx_fp8 + ((RE + 255u) & ~static_cast<size_t>(255u)));
            float* router_f32_out = fp8_router_ ? nullptr : b.nrm;
            if (!s.msgs) {
                attnres_mix_norm_fp8(fst, w.ffn_query, w.ffn_norm, rows, g_.rms_eps, fx_fp8, fx_scale, router_f32_out,
                                     stream);
            } else {
                attnres_mix_inv(fst, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                stream);
                ctrl_down_pair_wmma(b.mix, b.msg, b.inv_dest, b.inv_msg + (size_t) 3 * rows, w.ctrl_down[3], b.hid,
                                    rows, g_.gate_rank, stream);
                ctrl_up_blend_norm_fp8(b.hid, w.ctrl_gf[3], b.mix, b.msg, w.ffn_norm, g_.rms_eps, fx_fp8, fx_scale,
                                       router_f32_out, rows, g_.gate_rank, stream);
            }
            router_fp8_ready = fp8_router_;
        } else {
            if (!s.msgs) {
                attnres_mix_norm_fp16(fst, w.ffn_query, 1, w.ffn_norm, nullptr, nullptr, rows, g_.rms_eps, b.xh_qkv,
                                      (int64_t) RE, b.nrm, stream);
            } else {
                attnres_mix_inv(fst, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                stream);
                ctrl_down_pair_wmma(b.mix, b.msg, b.inv_dest, b.inv_msg + (size_t) 3 * rows, w.ctrl_down[3], b.hid,
                                    rows, g_.gate_rank, stream);
                ctrl_up_blend(b.hid, w.ctrl_gf[3], b.mix, b.msg, b.mix, rows, g_.gate_rank, stream);
                rms_norm_to_fp16(b.mix, w.ffn_norm, rows, g_.rms_eps, b.xh_qkv, b.nrm, stream);
            }
        }
        mark1(6);  // ffn_mix_ctrl

        experts_on(b, mmq_ctx, w, l, rows, -1, stream, true, false, router_fp8_ready);
        mark1(use_fp4_fp8 ? 7 : 8);  // moe (fp4 / q8+comb)
        post_conv(b.moe, pos_ptr, w.ffn_post_conv, m_ring, b.resid, rows, pp_buf(b, s.out, slot_idx), stream);
        mark1(9);  // post_conv_m
    }

    model::Result run_pp2(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r,
                          std::vector<int32_t>& hist, int32_t pad) {
        const std::vector<int> chunks = build_pp2_chunks(n);
        const int E = g_.n_embd;
        const int total_steps = (int) walk_.steps.size();
        const size_t elem = m_.cache_fp8() ? 1 : 2;
        const size_t cell_half_bytes = (size_t) (kKvHeads / 2) * kHeadDim * elem;
        const int n_chunks = (int) chunks.size();
        if (prof_on_) {
            prof_target_chunk_ = (n_chunks >= 3) ? (n_chunks / 2) : 0;
            prof_s0_bkts_.fill(0.0);
            prof_s1_bkts_.fill(0.0);
        }

        pp_sync_in(pos);

        // Fresh dependency state per run_pp2 invocation (sessions can be reused across prompts!)
        std::array<bool, 2> s0_armed{false, false};
        std::array<bool, 2> s1_armed{false, false};
        std::array<bool, 2> act_armed{false, false};
        std::array<bool, 2> tap_armed{false, false};
        std::array<bool, 2> ds_armed{false, false};
        std::array<int, 4> prog_rows{};
        cudaEvent_t last_s0 = nullptr, last_s1 = nullptr;
        const int s1_span = total_steps - pp_cut_;
        const int s1_cp0 = pp_cut_ + s1_span / 3;
        const int s1_cp1 = pp_cut_ + (2 * s1_span) / 3;
        int s1_synced_through = -1;

        int t0 = 0, done_rows = 0;
        for (int k = 0; k < n_chunks; ++k) {
            if (r.stop && r.stop()) break;
            const int rows = chunks[(size_t) k];
            const int s = k & 1;
            const int64_t pos0 = pos + t0;
            const int pc = (prof_on_ && k < kProfMaxChunks) ? k : -1;

            // --- GPU 0 compute: embed + Stage 0 ---
            cudaSetDevice(dev0_);
            if (act_armed[(size_t) s]) cudaStreamWaitEvent(stream_, ev_act_sent_[s], 0);
            if (pc >= 0) cudaEventRecord(prof_ev0_[pc][0], stream_);
            prompt_rows(pp_pos(b_, s), pos0, rows, b_.dbounds, stream_);
            float* x0 = pp_buf(b_, Buf::X0, s);
            if (emb) {
                cudaMemcpyAsync(x0, emb + (size_t) t0 * E, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_);
            } else {
                cudaMemcpyAsync(b_.tokd, tokens + t0, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_);
                bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, b_.tokd, rows, E, b_.mix, stream_);
                bk::rms_norm_rows(b_.mix, m_.embed_norm(), rows, E, g_.rms_eps, x0, stream_);
            }
            bool ds_waited = false;
            bool p2p_waited_s1 = false;
            auto ensure_p2p_s1_ready = [&]() {
                if (!p2p_waited_s1 && s1_armed[(size_t) s]) {
                    cudaStreamWaitEvent(p2p_s0_, ev_s1_done_[s], 0);
                    p2p_waited_s1 = true;
                }
            };
            for (int si = 0; si < pp_cut_; ++si) {
                const Step& stp = walk_.steps[(size_t) si];
                const Visit& v = g_.visits[(size_t) stp.visit];
                if (const int dk = ds_->slot_of_visit(stp.visit); dk >= 0) {
                    if (ds_->on() && ds_armed[(size_t) s] && !ds_waited) {
                        cudaStreamWaitEvent(stream_, ev_ds_done_[s], 0);
                        ds_waited = true;
                    }
                    cudaMemcpyAsync(ds_->tap(dk) + (size_t) s * kPpMaxChunk * E, pp_buf(b_, stp.hid, s),
                                    (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
                }
                const VisitCache& c = (*vc_)[(size_t) v.slot];
                layer_pp2_visit(b_, mmq_, m_.layer(v.layer), c, pp_vc0_[(size_t) v.slot], c.a_ring, c.m_ring, stp,
                                v.layer, rows, pos0, s, stream_, 0, pc);
                const int out_id = (int) stp.out;
                if (si < pp_cut_ - 1 && pp_is_live_[(size_t) out_id] && pp_live_last_si_[(size_t) out_id] == si) {
                    cudaEventRecord(ev_live_ready_[s][out_id], stream_);
                    ensure_p2p_s1_ready();
                    cudaStreamWaitEvent(p2p_s0_, ev_live_ready_[s][out_id], 0);
                    hipMemcpyPeerAsync(pp_buf(b1_, stp.out, s), dev1_, pp_buf(b_, stp.out, s), dev0_,
                                       (size_t) rows * E * 4, p2p_s0_);
                }
            }
            if (pc >= 0) cudaEventRecord(prof_ev0_[pc][1], stream_);
            cudaEventRecord(ev_s0_done_[s], stream_);
            s0_armed[(size_t) s] = true;
            last_s0 = ev_s0_done_[s];

            // --- GPU 0 P2P push: remaining boundary activations + Stage-0 full KV ---
            cudaStreamWaitEvent(p2p_s0_, ev_s0_done_[s], 0);
            ensure_p2p_s1_ready();
            if (pc >= 0) cudaEventRecord(prof_ev0_[pc][2], p2p_s0_);
            for (Buf lb : pp_live_bufs_) {
                const int last_si = pp_live_last_si_[(int) lb];
                if (last_si == pp_cut_ - 1 || last_si < 0) {
                    hipMemcpyPeerAsync(pp_buf(b1_, lb, s), dev1_, pp_buf(b_, lb, s), dev0_, (size_t) rows * E * 4,
                                       p2p_s0_);
                }
            }
            cudaEventRecord(ev_act_sent_[s], p2p_s0_);
            act_armed[(size_t) s] = true;
            if (pc >= 0) cudaEventRecord(prof_ev0_[pc][3], p2p_s0_);
            for (int slot = 0; slot < (int) vc_->size(); ++slot) {
                if (!pp_slot_stage0_[(size_t) slot]) continue;
                const VisitCache& peer_c = (*peer_vc_)[(size_t) slot];
                if (peer_c.ring) continue;
                const VisitCache& sh = pp_vc0_[(size_t) slot];
                const size_t off = (size_t) pos0 * cell_half_bytes;
                const size_t bytes = (size_t) rows * cell_half_bytes;
                hipMemcpyPeerAsync(static_cast<uint8_t*>(peer_c.k) + off, dev1_, static_cast<const uint8_t*>(sh.k) + off,
                                   dev0_, bytes, p2p_s0_);
                hipMemcpyPeerAsync(static_cast<uint8_t*>(peer_c.v) + off, dev1_, static_cast<const uint8_t*>(sh.v) + off,
                                   dev0_, bytes, p2p_s0_);
            }

            // --- GPU 1 compute: embed X0 (parallel!) + Stage 1 ---
            cudaSetDevice(dev1_);
            if (pc >= 0) cudaEventRecord(prof_ev1_[pc][0], peer_stream_);
            prompt_rows(pp_pos(b1_, s), pos0, rows, b1_.dbounds, peer_stream_);
            float* x1 = pp_buf(b1_, Buf::X0, s);
            if (emb) {
                cudaMemcpyAsync(x1, emb + (size_t) t0 * E, (size_t) rows * E * 4, cudaMemcpyHostToDevice, peer_stream_);
            } else {
                cudaMemcpyAsync(b1_.tokd, tokens + t0, (size_t) rows * 4, cudaMemcpyHostToDevice, peer_stream_);
                bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, b1_.tokd, rows, E, b1_.mix,
                                  peer_stream_);
                bk::rms_norm_rows(b1_.mix, m_.embed_norm_peer(), rows, E, g_.rms_eps, x1, peer_stream_);
            }
            cudaStreamWaitEvent(peer_stream_, ev_act_sent_[s], 0);
            if (ds_->on() && tap_armed[(size_t) s]) cudaStreamWaitEvent(peer_stream_, ev_tap_sent_[s], 0);
            if (pc >= 0) cudaEventRecord(prof_ev1_[pc][1], peer_stream_);
            for (int si = pp_cut_; si < total_steps; ++si) {
                const Step& stp = walk_.steps[(size_t) si];
                const Visit& v = g_.visits[(size_t) stp.visit];
                if (const int dk = ds_->slot_of_visit(stp.visit); dk >= 0) {
                    cudaMemcpyAsync(pp_ds_s1_tmp_[s][(size_t) dk], pp_buf(b1_, stp.hid, s), (size_t) rows * E * 4,
                                    cudaMemcpyDeviceToDevice, peer_stream_);
                }
                const VisitCache& peer_c = (*peer_vc_)[(size_t) v.slot];
                layer_pp2_visit(b1_, *mmq1_, m_.peer_layer(v.layer), pp_vc1_[(size_t) v.slot], peer_c, peer_c.a_ring,
                                peer_c.m_ring, stp, v.layer, rows, pos0, s, peer_stream_, 1, pc);
                if (k == n_chunks - 1 && (si == s1_cp0 || si == s1_cp1) && si < total_steps - 1 &&
                    si > s1_synced_through) {
                    const int cp_idx = (si == s1_cp0) ? 0 : 1;
                    const int64_t end_pos_f = pos0 + rows;
                    const int64_t swa_keep_f = std::min<int64_t>(end_pos_f, (int64_t) g_.window + kDecodeRows);
                    const size_t kv_ring_bytes = (size_t) kConvRing * (kKvHeads / 2) * kHeadDim * sizeof(float);
                    const size_t am_ring_bytes = (size_t) kConvRing * (size_t) E * sizeof(float);
                    cudaEventRecord(ev_s1_mid_[cp_idx], peer_stream_);
                    cudaStreamWaitEvent(p2p_s1_, ev_s1_mid_[cp_idx], 0);
                    pp_push_s1_slots_range(s1_synced_through + 1, si, end_pos_f, swa_keep_f, cell_half_bytes,
                                           kv_ring_bytes, am_ring_bytes);
                    s1_synced_through = si;
                }
            }
            if (ds_->on()) {
                MixStates st;
                for (int i = 0; i < walk_.n_blocks; ++i) st.s[st.n++] = pp_buf(b1_, walk_.blocks[i], s);
                st.s[st.n++] = pp_buf(b1_, walk_.final_hid, s);
                attnres_mix(st, m_.output_query_peer(), 1, rows, 1e-6f, b1_.mix, (int64_t) rows * E, peer_stream_);
                bk::rms_norm_rows(b1_.mix, m_.output_norm_peer(), rows, E, g_.rms_eps,
                                  pp_ds_s1_tmp_[s][(size_t) kDsTargets - 1], peer_stream_);
            }
            if (pc >= 0) cudaEventRecord(prof_ev1_[pc][2], peer_stream_);
            cudaEventRecord(ev_s1_done_[s], peer_stream_);
            cudaEventRecord(ev_prog_s1_[k & 3], peer_stream_);
            s1_armed[(size_t) s] = true;
            last_s1 = ev_s1_done_[s];

            // --- GPU 1 P2P push: Stage-1 DSpark taps -> GPU 0 + Stage-1 full KV -> GPU 0 ---
            cudaStreamWaitEvent(p2p_s1_, ev_s1_done_[s], 0);
            if (ds_->on()) {
                if (ds_armed[(size_t) s]) cudaStreamWaitEvent(p2p_s1_, ev_ds_done_[s], 0);
                for (int dk : pp_s1_ds_slots_) {
                    hipMemcpyPeerAsync(ds_->tap(dk) + (size_t) s * kPpMaxChunk * E, dev0_, pp_ds_s1_tmp_[s][(size_t) dk],
                                       dev1_, (size_t) rows * E * 4, p2p_s1_);
                }
            }
            for (int slot = 0; slot < (int) vc_->size(); ++slot) {
                if (!pp_slot_stage1_[(size_t) slot]) continue;
                const VisitCache& local_c = (*vc_)[(size_t) slot];
                if (local_c.ring) continue;
                const VisitCache& sh = pp_vc1_[(size_t) slot];
                const size_t off = (size_t) pos0 * cell_half_bytes;
                const size_t bytes = (size_t) rows * cell_half_bytes;
                hipMemcpyPeerAsync(static_cast<uint8_t*>(local_c.k) + off, dev0_,
                                   static_cast<const uint8_t*>(sh.k) + off, dev1_, bytes, p2p_s1_);
                hipMemcpyPeerAsync(static_cast<uint8_t*>(local_c.v) + off, dev0_,
                                   static_cast<const uint8_t*>(sh.v) + off, dev1_, bytes, p2p_s1_);
            }
            if (ds_->on()) {
                cudaEventRecord(ev_tap_sent_[s], p2p_s1_);
                tap_armed[(size_t) s] = true;
            }

            // --- GPU 0 DSpark commit (overlaps Stage 0 of chunk k+1!) ---
            cudaSetDevice(dev0_);
            if (ds_->on()) {
                cudaStreamWaitEvent(ds_stream_, ev_s0_done_[s], 0);
                cudaStreamWaitEvent(ds_stream_, ev_tap_sent_[s], 0);
                if (pc >= 0) cudaEventRecord(prof_ev0_[pc][4], ds_stream_);
                prompt_rows(pp_ds_pos_[s], pos0, rows, pp_ds_dbounds_, ds_stream_);
                ds_->commit_prompt(pp_ds_pos_[s], pos0, rows, s * kPpMaxChunk, pos + n, ds_stream_);
                if (pc >= 0) cudaEventRecord(prof_ev0_[pc][5], ds_stream_);
                cudaEventRecord(ev_ds_done_[s], ds_stream_);
                ds_armed[(size_t) s] = true;
            }

            ds_->note(pos0, rows);
            if (tokens) hist.insert(hist.end(), tokens + t0, tokens + t0 + rows);
            else hist.insert(hist.end(), (size_t) rows, pad);
            t0 += rows;
            done_rows += rows;
            prog_rows[k & 3] = done_rows;

            if (r.progress && k >= 3) {
                cudaSetDevice(dev1_);
                cudaEventSynchronize(ev_prog_s1_[(k - 2) & 3]);
                cudaSetDevice(dev0_);
                r.progress(prog_rows[(k - 2) & 3]);
            }
        }

        if (prof_on_) cudaEventRecord(prof_sync_ev0_, stream_);
        pp_sync_out(pos, done_rows, last_s0, last_s1, s1_synced_through);

        cudaSetDevice(dev0_);
        const cudaError_t e0 = cudaStreamSynchronize(stream_);
        const cudaError_t ep0 = cudaStreamSynchronize(p2p_s0_);
        const cudaError_t eds = cudaStreamSynchronize(ds_stream_);
        cudaSetDevice(dev1_);
        const cudaError_t e1 = cudaStreamSynchronize(peer_stream_);
        const cudaError_t ep1 = cudaStreamSynchronize(p2p_s1_);
        cudaSetDevice(dev0_);
        if (e0 != cudaSuccess || ep0 != cudaSuccess || eds != cudaSuccess || e1 != cudaSuccess || ep1 != cudaSuccess)
            return {model::Status::Error, "inkling2: the PP2 prompt failed"};

        if (prof_on_) {
            const int nc = std::min(n_chunks, kProfMaxChunks);
            std::fprintf(stderr, "=== PP2 PROMPT PROFILE (%d tokens, %d chunks, cut=%d, level=%d) ===\n", done_rows, n_chunks,
                         pp_cut_, prof_level_);
            double sum_s0 = 0, sum_act = 0, sum_wait1 = 0, sum_s1 = 0, sum_ds = 0;
            for (int c = 0; c < nc; ++c) {
                float s0_ms = 0, act_ms = 0, w1_ms = 0, s1_ms = 0, ds_ms = 0;
                cudaSetDevice(dev0_);
                cudaEventElapsedTime(&s0_ms, prof_ev0_[c][0], prof_ev0_[c][1]);
                cudaEventElapsedTime(&act_ms, prof_ev0_[c][2], prof_ev0_[c][3]);
                if (ds_->on()) cudaEventElapsedTime(&ds_ms, prof_ev0_[c][4], prof_ev0_[c][5]);
                cudaSetDevice(dev1_);
                cudaEventElapsedTime(&w1_ms, prof_ev1_[c][0], prof_ev1_[c][1]);
                cudaEventElapsedTime(&s1_ms, prof_ev1_[c][1], prof_ev1_[c][2]);
                cudaSetDevice(dev0_);
                sum_s0 += s0_ms;
                sum_act += act_ms;
                sum_wait1 += w1_ms;
                sum_s1 += s1_ms;
                sum_ds += ds_ms;
                std::fprintf(stderr, "  chunk[%d] rows=%4d | S0=%6.2f ms | actP2P=%5.2f ms | wait1=%6.2f ms | S1=%6.2f ms | dspark=%5.2f ms\n",
                             c, chunks[(size_t) c], s0_ms, act_ms, w1_ms, s1_ms, ds_ms);
            }
            float wall_ms = 0;
            cudaEventElapsedTime(&wall_ms, prof_ev0_[0][0], prof_ev0_[nc - 1][1]);
            std::fprintf(stderr, "  SUM(%d): S0=%.2f ms | actP2P=%.2f ms | wait1=%.2f ms | S1=%.2f ms | dspark=%.2f ms | s0_span=%.2f ms\n",
                         nc, sum_s0, sum_act, sum_wait1, sum_s1, sum_ds, wall_ms);
            if (prof_level_ >= 2) {
                static const char* kBktNames[10] = {"mix_ctrl", "qkv_gemm", "attn_prep", "attn_prompt", "gate_o",
                                                    "post_conv_a", "ffn_mix_ctrl", "moe_fp4", "moe_q8", "post_conv_m"};
                std::fprintf(stderr, "  CHUNK[%d] BUCKETS (rows=%d):\n", prof_target_chunk_,
                             chunks[(size_t) prof_target_chunk_]);
                for (int i = 0; i < 10; ++i) {
                    std::fprintf(stderr, "    %-13s | S0=%6.2f ms | S1=%6.2f ms | tot=%6.2f ms\n",
                                 kBktNames[i], prof_s0_bkts_[(size_t) i], prof_s1_bkts_[(size_t) i],
                                 prof_s0_bkts_[(size_t) i] + prof_s1_bkts_[(size_t) i]);
                }
            }
        }

        if (r.progress && done_rows > 0) r.progress(done_rows);
        return {};
    }
#endif

    void layer_phase_a(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w, const VisitCache& c, const Step& s, int l, int rows,
                       int64_t pos0, int kv_heads, cudaStream_t stream) {
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const int heads = kv_heads * 3;
        const int out_dim = heads * kHeadDim;
        const int proj_q = heads * (kHeadDim * 2 + kRel + 1);
        const int proj_kv = kv_heads * (kHeadDim + kConv);
        const int row_k = proj_q;
        const int row_v = proj_q + proj_kv;
        const float* hid = buf(b, s.hid);
        const float* blocks[kMaxMix];
        for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(b, s.blocks[i]);
        // the attention's inputs
#if defined(BASALT_HIP)
        if (E == kWidth && (E % 64) == 0 && (!s.msgs || w.attn_query)) {
            const size_t row_bytes = (size_t) E / 32 * 34;
            const size_t xq_stride = (RE + 15u) & ~static_cast<size_t>(15u);
            const int64_t xd_stride = (int64_t) (((size_t) rows * (E >> 5) + 7u) & ~static_cast<size_t>(7u));
            int8_t* xq0 = reinterpret_cast<int8_t*>(b.xh_qkv);
            int8_t* xq1 = xq0 + xq_stride;
            int8_t* xq2 = xq0 + 2 * xq_stride;
            const size_t xd_byte_off = (!s.msgs && !full) ? xq_stride : (3 * xq_stride);
            uint16_t* xd0 = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(b.xh_qkv) + xd_byte_off);
            uint16_t* xd1 = xd0 + xd_stride;
            uint16_t* xd2 = xd0 + 2 * xd_stride;
            const bool use_proj_fp8 = (!q8_prefill_i8_ && q8_prefill_fp8_proj_ && w.proj_fp8 && w.proj_fp8_scale);
            const size_t xf_stride = (RE + 255u) & ~static_cast<size_t>(255u);
            const size_t xsd_stride = ((size_t) rows + 63u) & ~static_cast<size_t>(63u);
            uint8_t* xf0 = reinterpret_cast<uint8_t*>(b.xh_qkv);
            uint8_t* xf1 = xf0 + xf_stride;
            uint8_t* xf2 = xf0 + 2 * xf_stride;
            float* xsd0 = reinterpret_cast<float*>(xf0 + 3 * xf_stride);
            float* xsd1 = xsd0 + xsd_stride;
            float* xsd2 = xsd0 + 2 * xsd_stride;
            if (s.msgs) {
                MixStates st;
                for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
                st.s[st.n++] = hid;
                const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm,
                                      full ? w.v_norm : w.attn_norm};
                if (!q8_prefill_i8_ && g_.gate_rank > 0 && (g_.gate_rank % 16) == 0 && g_.gate_rank <= 64) {
                    msg_mix_weights_s3(buf(b, s.bank[0]), buf(b, s.bank[1]), w.msg_query, rows, 1e-6f, b.msg_w,
                                       (int64_t) rows, b.inv_msg, (int64_t) rows, b.msg, stream);
                    attnres_mix_inv(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest,
                                    (int64_t) rows, stream);
                    const float* in_d[3];
                    for (int j = 0; j < 3; ++j) in_d[j] = b.mix + (full ? j : 0) * RE;
                    ctrl_down_3stream_wmma(in_d[0], in_d[1], in_d[2], !full, buf(b, s.bank[0]), buf(b, s.bank[1]),
                                           b.inv_dest, (int64_t) rows, b.msg_w, (int64_t) rows, b.inv_msg,
                                           (int64_t) rows, w.ctrl_down[0], w.ctrl_down[1], w.ctrl_down[2], b.hid,
                                           (int64_t) rows * g_.gate_rank, rows, g_.gate_rank, stream);
                    if (use_proj_fp8) {
                        ctrl_up_blend_norm_3stream_fp8(b.hid, (int64_t) rows * g_.gate_rank, w.ctrl_gf[0], w.ctrl_gf[1],
                                                       w.ctrl_gf[2], in_d[0], in_d[1], in_d[2], !full, buf(b, s.bank[0]),
                                                       buf(b, s.bank[1]), b.msg_w, (int64_t) rows, wn[0], wn[1], wn[2],
                                                       g_.rms_eps, xf0, (int64_t) xf_stride, xsd0,
                                                       (int64_t) xsd_stride, rows, g_.gate_rank, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                             b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_fp8(xf1, xsd1, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                                     b.yk, rows, proj_kv, E, stream);
                            prefill::q8hip::gemm_fp8(xf2, xsd2, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                                     b.yv, rows, proj_kv, E, stream);
                        }
                    } else {
                        ctrl_up_blend_norm_3stream_fp16(b.hid, (int64_t) rows * g_.gate_rank, w.ctrl_gf[0], w.ctrl_gf[1],
                                                        w.ctrl_gf[2], in_d[0], in_d[1], in_d[2], !full, buf(b, s.bank[0]),
                                                        buf(b, s.bank[1]), b.msg_w, (int64_t) rows, wn[0], wn[1], wn[2],
                                                        g_.rms_eps, b.xh_qkv, (int64_t) RE, rows, g_.gate_rank, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg(b.xh_qkv, b.xh_qkv + RE, b.xh_qkv + 2 * RE, w.proj, b.yq, b.yk,
                                                         b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm(b.xh_qkv, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + RE, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv,
                                                 E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + 2 * RE, w.proj + (size_t) row_v * row_bytes, b.yv, rows,
                                                 proj_kv, E, stream);
                        }
                    }
                } else {
                    msg_mix_all4_inv(buf(b, s.bank[0]), buf(b, s.bank[1]), w.msg_query, rows, 1e-6f, b.msg_all,
                                     (int64_t) RE, b.inv_msg, (int64_t) rows, stream);
                    attnres_mix_inv(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest,
                                    (int64_t) rows, stream);
                    const float* in_d[3];
                    for (int j = 0; j < 3; ++j) in_d[j] = b.mix + (full ? j : 0) * RE;
                    // controller j writes mix slot j; a sliding-window layer's one input feeds all three, so slot 0 goes last
                    for (const int j : {1, 2, 0}) {
                        const float* inv_d = b.inv_dest + (size_t) (full ? j : 0) * rows;
                        const float* inv_m = b.inv_msg + (size_t) j * rows;
                        const float* msg_j = b.msg_all + (size_t) j * RE;
                        ctrl_down_pair_wmma(in_d[j], msg_j, inv_d, inv_m, w.ctrl_down[j], b.hid, rows, g_.gate_rank, stream);
                        ctrl_up_blend(b.hid, w.ctrl_gf[j], in_d[j], msg_j, b.mix + (size_t) j * RE, rows, g_.gate_rank,
                                      stream);
                    }
                    if (q8_prefill_i8_) {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_q8(b.mix + (size_t) j * RE, wn[j], rows, g_.rms_eps,
                                           xq0 + (size_t) j * xq_stride, xd0 + (size_t) j * xd_stride, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg_q8(xq0, xd0, xq1, xd1, xq2, xd2, w.proj, b.yq, b.yk, b.yv, rows,
                                                            proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_q8(xq0, xd0, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_q8(xq1, xd1, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv, E,
                                                    stream);
                            prefill::q8hip::gemm_q8(xq2, xd2, w.proj + (size_t) row_v * row_bytes, b.yv, rows, proj_kv, E,
                                                    stream);
                        }
                    } else if (use_proj_fp8) {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_fp8(b.mix + (size_t) j * RE, wn[j], rows, g_.rms_eps, xf0 + (size_t) j * xf_stride,
                                            xsd0 + (size_t) j * xsd_stride, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                             b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_fp8(xf1, xsd1, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                                     b.yk, rows, proj_kv, E, stream);
                            prefill::q8hip::gemm_fp8(xf2, xsd2, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                                     b.yv, rows, proj_kv, E, stream);
                        }
                    } else {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_fp16(b.mix + (size_t) j * RE, wn[j], rows, g_.rms_eps, b.xh_qkv + (size_t) j * RE,
                                             nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg(b.xh_qkv, b.xh_qkv + RE, b.xh_qkv + 2 * RE, w.proj, b.yq, b.yk,
                                                         b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm(b.xh_qkv, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + RE, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv,
                                                 E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + 2 * RE, w.proj + (size_t) row_v * row_bytes, b.yv, rows,
                                                 proj_kv, E, stream);
                        }
                    }
                }
            } else if (!w.attn_query) {
                if (!full) {
                    if (q8_prefill_i8_) {
                        rms_norm_to_q8(hid, w.attn_norm, rows, g_.rms_eps, xq0, xd0, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_split_q8(xq0, xd0, w.proj, b.yq, b.yk, b.yv, rows, proj_q, proj_kv,
                                                              proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_q8(xq0, xd0, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_q8(xq0, xd0, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv, E,
                                                    stream);
                            prefill::q8hip::gemm_q8(xq0, xd0, w.proj + (size_t) row_v * row_bytes, b.yv, rows, proj_kv, E,
                                                    stream);
                        }
                    } else if (use_proj_fp8) {
                        rms_norm_to_fp8(hid, w.attn_norm, rows, g_.rms_eps, xf0, xsd0, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_split_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, b.yk, b.yv,
                                                               rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                                     b.yk, rows, proj_kv, E, stream);
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                                     b.yv, rows, proj_kv, E, stream);
                        }
                    } else {
                        rms_norm_to_fp16(hid, w.attn_norm, rows, g_.rms_eps, b.xh_qkv, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_split(b.xh_qkv, w.proj, b.yq, b.yk, b.yv, rows, proj_q, proj_kv,
                                                           proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm(b.xh_qkv, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm(b.xh_qkv, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv, E,
                                                 stream);
                            prefill::q8hip::gemm(b.xh_qkv, w.proj + (size_t) row_v * row_bytes, b.yv, rows, proj_kv, E,
                                                 stream);
                        }
                    }
                } else {
                    const float* wn[3] = {w.q_norm, w.k_norm, w.v_norm};
                    if (q8_prefill_i8_) {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_q8(hid, wn[j], rows, g_.rms_eps, xq0 + (size_t) j * xq_stride,
                                           xd0 + (size_t) j * xd_stride, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg_q8(xq0, xd0, xq1, xd1, xq2, xd2, w.proj, b.yq, b.yk, b.yv, rows,
                                                            proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_q8(xq0, xd0, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_q8(xq1, xd1, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv, E,
                                                    stream);
                            prefill::q8hip::gemm_q8(xq2, xd2, w.proj + (size_t) row_v * row_bytes, b.yv, rows, proj_kv, E,
                                                    stream);
                        }
                    } else if (use_proj_fp8) {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_fp8(hid, wn[j], rows, g_.rms_eps, xf0 + (size_t) j * xf_stride,
                                            xsd0 + (size_t) j * xsd_stride, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                             b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm_fp8(xf1, xsd1, w.proj_fp8 + (size_t) row_k * E, w.proj_fp8_scale + row_k,
                                                     b.yk, rows, proj_kv, E, stream);
                            prefill::q8hip::gemm_fp8(xf2, xsd2, w.proj_fp8 + (size_t) row_v * E, w.proj_fp8_scale + row_v,
                                                     b.yv, rows, proj_kv, E, stream);
                        }
                    } else {
                        for (int j = 0; j < 3; ++j)
                            rms_norm_to_fp16(hid, wn[j], rows, g_.rms_eps, b.xh_qkv + (size_t) j * RE, nullptr, stream);
                        if (row_k == proj_q && row_v == proj_q + proj_kv) {
                            prefill::q8hip::gemm_qkv_seg(b.xh_qkv, b.xh_qkv + RE, b.xh_qkv + 2 * RE, w.proj, b.yq, b.yk,
                                                         b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                        } else {
                            prefill::q8hip::gemm(b.xh_qkv, w.proj, b.yq, rows, proj_q, E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + RE, w.proj + (size_t) row_k * row_bytes, b.yk, rows,
                                                 proj_kv, E, stream);
                            prefill::q8hip::gemm(b.xh_qkv + 2 * RE, w.proj + (size_t) row_v * row_bytes, b.yv, rows,
                                                 proj_kv, E, stream);
                        }
                    }
                }
            } else {
                MixStates st;
                for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
                st.s[st.n++] = hid;
                if (q8_prefill_i8_) {
                    attnres_mix_norm_q8(st, w.attn_query, full ? 3 : 1, full ? w.q_norm : w.attn_norm, w.k_norm,
                                        w.v_norm, rows, g_.rms_eps, xq0, (int64_t) xq_stride, xd0, xd_stride, nullptr,
                                        stream);
                    if (!full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_split_q8(xq0, xd0, w.proj, b.yq, b.yk, b.yv, rows, proj_q, proj_kv,
                                                          proj_kv, E, stream);
                    } else if (full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_seg_q8(xq0, xd0, xq1, xd1, xq2, xd2, w.proj, b.yq, b.yk, b.yv, rows,
                                                        proj_q, proj_kv, proj_kv, E, stream);
                    } else {
                        prefill::q8hip::gemm_q8(xq0, xd0, w.proj, b.yq, rows, proj_q, E, stream);
                        prefill::q8hip::gemm_q8(full ? xq1 : xq0, full ? xd1 : xd0, w.proj + (size_t) row_k * row_bytes,
                                                b.yk, rows, proj_kv, E, stream);
                        prefill::q8hip::gemm_q8(full ? xq2 : xq0, full ? xd2 : xd0, w.proj + (size_t) row_v * row_bytes,
                                                b.yv, rows, proj_kv, E, stream);
                    }
                } else if (use_proj_fp8) {
                    attnres_mix_norm_fp8(st, w.attn_query, full ? 3 : 1, full ? w.q_norm : w.attn_norm, w.k_norm,
                                         w.v_norm, rows, g_.rms_eps, xf0, (int64_t) xf_stride, xsd0,
                                         (int64_t) xsd_stride, nullptr, stream);
                    if (!full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_split_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, b.yk, b.yv,
                                                           rows, proj_q, proj_kv, proj_kv, E, stream);
                    } else if (full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_seg_fp8(xf0, xsd0, xf1, xsd1, xf2, xsd2, w.proj_fp8, w.proj_fp8_scale,
                                                         b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                    } else {
                        prefill::q8hip::gemm_fp8(xf0, xsd0, w.proj_fp8, w.proj_fp8_scale, b.yq, rows, proj_q, E, stream);
                        prefill::q8hip::gemm_fp8(full ? xf1 : xf0, full ? xsd1 : xsd0, w.proj_fp8 + (size_t) row_k * E,
                                                 w.proj_fp8_scale + row_k, b.yk, rows, proj_kv, E, stream);
                        prefill::q8hip::gemm_fp8(full ? xf2 : xf0, full ? xsd2 : xsd0, w.proj_fp8 + (size_t) row_v * E,
                                                 w.proj_fp8_scale + row_v, b.yv, rows, proj_kv, E, stream);
                    }
                } else {
                    attnres_mix_norm_fp16(st, w.attn_query, full ? 3 : 1, full ? w.q_norm : w.attn_norm, w.k_norm,
                                          w.v_norm, rows, g_.rms_eps, b.xh_qkv, (int64_t) RE, nullptr, stream);
                    if (!full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_split(b.xh_qkv, w.proj, b.yq, b.yk, b.yv, rows, proj_q, proj_kv, proj_kv,
                                                       E, stream);
                    } else if (full && row_k == proj_q && row_v == proj_q + proj_kv) {
                        prefill::q8hip::gemm_qkv_seg(b.xh_qkv, b.xh_qkv + RE, b.xh_qkv + 2 * RE, w.proj, b.yq, b.yk,
                                                     b.yv, rows, proj_q, proj_kv, proj_kv, E, stream);
                    } else {
                        prefill::q8hip::gemm(b.xh_qkv, w.proj, b.yq, rows, proj_q, E, stream);
                        prefill::q8hip::gemm(b.xh_qkv + (full ? RE : 0), w.proj + (size_t) row_k * row_bytes, b.yk, rows,
                                             proj_kv, E, stream);
                        prefill::q8hip::gemm(b.xh_qkv + (full ? 2 * RE : 0), w.proj + (size_t) row_v * row_bytes, b.yv,
                                             rows, proj_kv, E, stream);
                    }
                }
            }
        } else
#endif
        {
            const float* in[3] = {hid, hid, hid};
            if (w.attn_query) {
                MixStates st;
                for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
                st.s[st.n++] = hid;
                attnres_mix(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b.mix, (int64_t) RE, stream);
                for (int j = 0; j < 3; ++j) in[j] = b.mix + (full ? j : 0) * RE;
            }
            if (s.msgs) {
                // controller j writes mix slot j; a sliding-window layer's one input feeds all three, so slot 0 goes last
                for (const int j : {1, 2, 0}) {
                    message(b, s, w, j, rows, stream);
                    controller(b, w, j, in[j], b.msg, rows, b.mix + j * RE, stream);
                }
                for (int j = 0; j < 3; ++j) in[j] = b.mix + j * RE;
            }
            const bool one = !full && in[0] == in[1] && in[1] == in[2];
            if (one) {
                bk::rms_norm_rows(in[0], w.attn_norm, rows, E, g_.rms_eps, b.nrm, stream);
            } else {
                const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm,
                                      full ? w.v_norm : w.attn_norm};
                for (int j = 0; j < 3; ++j) bk::rms_norm_rows(in[j], wn[j], rows, E, g_.rms_eps, b.nrm + j * RE, stream);
            }
            // the projections: the query input's rows, then the key's, then the value's
            const size_t row_bytes = (size_t) E / 32 * 34;
#if defined(BASALT_HIP)
            if ((E % 64) == 0) {
                uint16_t* xh = reinterpret_cast<uint16_t*>(b.xqd);
                prefill::q8hip::f32_to_fp16(b.nrm, xh, (int64_t) rows * E, stream);
                prefill::q8hip::gemm(xh, w.proj, b.yq, rows, proj_q, E, stream);
                if (!one) prefill::q8hip::f32_to_fp16(b.nrm + RE, xh, (int64_t) rows * E, stream);
                prefill::q8hip::gemm(xh, w.proj + (size_t) row_k * row_bytes, b.yk, rows, proj_kv, E, stream);
                if (!one) prefill::q8hip::f32_to_fp16(b.nrm + 2 * RE, xh, (int64_t) rows * E, stream);
                prefill::q8hip::gemm(xh, w.proj + (size_t) row_v * row_bytes, b.yv, rows, proj_kv, E, stream);
            } else {
                quant(b, b.nrm, E, rows, 8, stream);
                product(b, mmq_ctx, w.proj, proj_q, E, rows, b.yq, stream);
                if (!one) quant(b, b.nrm + RE, E, rows, 8, stream);
                product(b, mmq_ctx, w.proj + (size_t) row_k * row_bytes, proj_kv, E, rows, b.yk, stream);
                if (!one) quant(b, b.nrm + 2 * RE, E, rows, 8, stream);
                product(b, mmq_ctx, w.proj + (size_t) row_v * row_bytes, proj_kv, E, rows, b.yv, stream);
            }
#else
            quant(b, b.nrm, E, rows, 8, stream);
            product(b, mmq_ctx, w.proj, proj_q, E, rows, b.yq, stream);
            if (!one) quant(b, b.nrm + RE, E, rows, 8, stream);
            product(b, mmq_ctx, w.proj + (size_t) row_k * row_bytes, proj_kv, E, rows, b.yk, stream);
            if (!one) quant(b, b.nrm + 2 * RE, E, rows, 8, stream);
            product(b, mmq_ctx, w.proj + (size_t) row_v * row_bytes, proj_kv, E, rows, b.yv, stream);
#endif
        }
        // convolutions, clips and the keys: a sliding-window visit stages the chunk's own, a full visit writes its cells
        const bool fp8 = m_.cache_fp8();
        AttnPrep ap;
        ap.yq = b.yq;
        ap.yk = b.yk;
        ap.yv = b.yv;
        ap.ldq = proj_q;
        ap.ldk = proj_kv;
        ap.ldv = proj_kv;
        ap.kv_heads = kv_heads;
        ap.pos = b.pos;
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
        ap.k_cache = c.ring ? b.k_stage : c.k;
        ap.v_cache = c.ring ? b.v_stage : c.v;
        ap.cap = c.ring ? kChunk : c.cap;
        ap.fp8 = fp8;
        ap.q = b.q;
        ap.r = b.r;
        ap.sink = b.sink;
        attn_prepare(ap, rows, stream);
        AttnPromptArgs aa;
        aa.q = b.q;
        aa.r = b.r;
        aa.sink = b.sink;
        aa.rel_table = w.rel_table;
        aa.pos0 = pos0;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.cap = c.cap;
        aa.k_chunk = ap.k_cache;
        aa.v_chunk = ap.v_cache;
        aa.chunk_cap = ap.cap;
        aa.fp8 = fp8;
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.kv_heads = kv_heads;
        attention_prompt(aa, rows, b.attn, stream);
        if (c.ring) stage_to_ring(b.k_stage, b.v_stage, kChunk, c.k, c.v, c.cap, pos0, rows, g_.window, fp8 ? 1 : 2, stream, kv_heads);
#if defined(BASALT_HIP)
        const bool use_out_fp8 = (!q8_prefill_i8_ && q8_prefill_fp8_out_ && w.out_fp8 && w.out_fp8_scale);
        if ((out_dim % 64) == 0 && q8_prefill_i8_) {
            int8_t* xq = reinterpret_cast<int8_t*>(b.xqd);
            uint16_t* xd = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(b.xqd) + (((size_t) rows * out_dim + 15u) & ~static_cast<size_t>(15u)));
            attn_gate_to_q8(b.attn, b.yq, rows, xq, xd, stream, kv_heads);
            prefill::q8hip::gemm_q8(xq, xd, w.out, b.o, rows, E, out_dim, stream);
        } else if ((out_dim % 64) == 0 && use_out_fp8) {
            uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(b.xqd);
            float* x_scale =
                reinterpret_cast<float*>(x_fp8 + (((size_t) rows * out_dim + 255u) & ~static_cast<size_t>(255u)));
            attn_gate_to_fp8(b.attn, b.yq, rows, x_fp8, x_scale, stream, kv_heads);
            prefill::q8hip::gemm_fp8(x_fp8, x_scale, w.out_fp8, w.out_fp8_scale, b.o, rows, E, out_dim, stream);
        } else if ((out_dim % 64) == 0) {
            uint16_t* xh = reinterpret_cast<uint16_t*>(b.xqd);
            attn_gate_to_fp16(b.attn, b.yq, rows, xh, stream, kv_heads);
            prefill::q8hip::gemm(xh, w.out, b.o, rows, E, out_dim, stream);
        } else {
            attn_gate(b.attn, b.yq, rows, b.q, stream, kv_heads);
            quant(b, b.q, out_dim, rows, 8, stream);
            product(b, mmq_ctx, w.out, E, out_dim, rows, b.o, stream);
        }
#else
        attn_gate(b.attn, b.yq, rows, b.q, stream, kv_heads);   // the queries are spent: the gated rows go there
        quant(b, b.q, out_dim, rows, 8, stream);
        product(b, mmq_ctx, w.out, E, out_dim, rows, b.o, stream);
#endif
    }

    void layer_phase_b(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w, const VisitCache& c, const Step& s, int l, int rows,
                       int ep_rank, cudaStream_t stream, bool skip_attn_postconv = false, bool skip_combine = false) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const float* hid = buf(b, s.hid);
        const bool boundary = g_.boundary(l);
        // the attention's convolution and the residual: a block's first layer starts a new sum
        if (!skip_attn_postconv)
            post_conv(b.o, b.pos, w.attn_post_conv, c.a_ring, boundary ? nullptr : hid, rows, b.resid, stream);
        // the MLP's input
        MixStates st;
        for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = buf(b, s.blocks[i]);
        if (boundary) st.s[st.n++] = hid;
        st.s[st.n++] = b.resid;
#if defined(BASALT_HIP)
        if (E == kWidth && (E % 64) == 0) {
            const bool rep_ep2 = ep_rank >= 0 && m_.tp2_replicated_experts();
            const int n_local =
                (ep_rank < 0 || rep_ep2) ? g_.n_expert : (ep_rank == 0 ? m_.tp2_n0_experts() : m_.tp2_n1_experts());
            const bool use_q8_i8 =
                (w.gu_type == 8 && w.d_type == 8 && n_local <= 1024 && (g_.n_ff_exp % 64) == 0 && q8_prefill_i8_);
            const bool use_moe_fp8 = is_fp4_fp8_layer(w) || is_q8_fp8_layer(w);
            const bool fast_ctrl = !q8_prefill_i8_ && g_.gate_rank > 0 && (g_.gate_rank % 16) == 0 && g_.gate_rank <= 64;
            bool router_fp8_ready = false;
            if (use_q8_i8) {
                int8_t* xq = reinterpret_cast<int8_t*>(b.xh_qkv);
                uint16_t* xd = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(b.xh_qkv) + ((RE + 15u) & ~static_cast<size_t>(15u)));
                if (!s.msgs) {
                    attnres_mix_norm_q8(st, w.ffn_query, 1, w.ffn_norm, nullptr, nullptr, rows, g_.rms_eps, xq,
                                        (int64_t) RE, xd, (int64_t) rows * (E >> 5), b.nrm, stream);
                } else {
                    attnres_mix_inv(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                    stream);
                    ctrl_down_pair_wmma(b.mix, b.msg_all + (size_t) 3 * RE, b.inv_dest, b.inv_msg + (size_t) 3 * rows,
                                        w.ctrl_down[3], b.hid, rows, g_.gate_rank, stream);
                    ctrl_up_blend(b.hid, w.ctrl_gf[3], b.mix, b.msg_all + (size_t) 3 * RE, b.mix, rows, g_.gate_rank,
                                  stream);
                    rms_norm_to_q8(b.mix, w.ffn_norm, rows, g_.rms_eps, xq, xd, b.nrm, stream);
                }
            } else if (use_moe_fp8) {
                uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(b.xh_qkv);
                float* x_scale = reinterpret_cast<float*>(x_fp8 + ((RE + 255u) & ~static_cast<size_t>(255u)));
                float* router_f32_out = fp8_router_ ? nullptr : b.nrm;
                if (!s.msgs) {
                    attnres_mix_norm_fp8(st, w.ffn_query, w.ffn_norm, rows, g_.rms_eps, x_fp8, x_scale,
                                         router_f32_out, stream);
                } else if (fast_ctrl) {
                    attnres_mix_inv(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                    stream);
                    ctrl_down_pair_wmma(b.mix, b.msg, b.inv_dest, b.inv_msg + (size_t) 3 * rows, w.ctrl_down[3],
                                        b.hid, rows, g_.gate_rank, stream);
                    ctrl_up_blend_norm_fp8(b.hid, w.ctrl_gf[3], b.mix, b.msg, w.ffn_norm, g_.rms_eps, x_fp8, x_scale,
                                           router_f32_out, rows, g_.gate_rank, stream);
                } else {
                    attnres_mix_inv(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                    stream);
                    ctrl_down_pair_wmma(b.mix, b.msg_all + (size_t) 3 * RE, b.inv_dest, b.inv_msg + (size_t) 3 * rows,
                                        w.ctrl_down[3], b.hid, rows, g_.gate_rank, stream);
                    ctrl_up_blend(b.hid, w.ctrl_gf[3], b.mix, b.msg_all + (size_t) 3 * RE, b.mix, rows, g_.gate_rank,
                                  stream);
                    rms_norm_to_fp8(b.mix, w.ffn_norm, rows, g_.rms_eps, x_fp8, x_scale, router_f32_out, stream);
                }
                router_fp8_ready = fp8_router_;
            } else if (!s.msgs) {
                attnres_mix_norm_fp16(st, w.ffn_query, 1, w.ffn_norm, nullptr, nullptr, rows, g_.rms_eps, b.xh_qkv,
                                      (int64_t) RE, b.nrm, stream);
            } else {
                const float* msg3 = fast_ctrl ? b.msg : (b.msg_all + (size_t) 3 * RE);
                attnres_mix_inv(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, b.inv_dest, (int64_t) rows,
                                stream);
                ctrl_down_pair_wmma(b.mix, msg3, b.inv_dest, b.inv_msg + (size_t) 3 * rows, w.ctrl_down[3], b.hid,
                                    rows, g_.gate_rank, stream);
                ctrl_up_blend(b.hid, w.ctrl_gf[3], b.mix, msg3, b.mix, rows, g_.gate_rank, stream);
                rms_norm_to_fp16(b.mix, w.ffn_norm, rows, g_.rms_eps, b.xh_qkv, b.nrm, stream);
            }
            experts_on(b, mmq_ctx, w, l, rows, ep_rank, stream, true, skip_combine, router_fp8_ready);
            return;
        }
#endif
        attnres_mix(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, stream);
        if (s.msgs) {
            message(b, s, w, 3, rows, stream);
            controller(b, w, 3, b.mix, b.msg, rows, b.mix, stream);
        }
        bk::rms_norm_rows(b.mix, w.ffn_norm, rows, E, g_.rms_eps, b.nrm, stream);
        experts_on(b, mmq_ctx, w, l, rows, ep_rank, stream, false, skip_combine);
    }

    // The routed experts of the chunk's normed MLP inputs (nrm) into moe: the router's scores as one product, the pairs
    // sorted by expert, the gate/up and down products per expert in two MMQ launches over the experts in place.
    void experts_on(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w, int l, int rows, int ep_rank, cudaStream_t stream,
                    [[maybe_unused]] bool fp16_ready = false, bool skip_combine = false,
                    [[maybe_unused]] bool router_fp8_ready = false) {
        const int E = g_.n_embd, F = g_.n_ff_exp, k = g_.n_used, pairs = rows * k;
#if defined(BASALT_HIP)
        const bool rep_ep2 = ep_rank >= 0 && m_.tp2_replicated_experts();
        const bool asym_ep2 = ep_rank >= 0 && m_.tp2_asym_experts();
        const int n_local =
            (ep_rank < 0 || rep_ep2) ? g_.n_expert : (ep_rank == 0 ? m_.tp2_n0_experts() : m_.tp2_n1_experts());
#else
        const bool rep_ep2 = false;
        const int n_local = (ep_rank >= 0 && !rep_ep2) ? g_.n_expert / 2 : g_.n_expert;
#endif
#if defined(BASALT_HIP)
        if (router_fp8_ready) {
            const uint8_t* x_fp8 = reinterpret_cast<const uint8_t*>(b.xh_qkv);
            const float* x_scale = reinterpret_cast<const float*>(
                x_fp8 + (((size_t) rows * E + 255u) & ~static_cast<size_t>(255u)));
            bk::fp8_rows_dot_f32w(x_fp8, x_scale, w.router, b.rlog, rows, g_.n_expert, E, stream);
        } else {
            bk::f32_rows_dot(b.nrm, w.router, b.rlog, rows, g_.n_expert, E, stream);
        }
#else
        bk::f32_rows_dot(b.nrm, w.router, b.rlog, rows, g_.n_expert, E, stream);
#endif
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = k;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        bk::router_select(b.rlog, w.router_bias, rows, ra, b.ids, b.rw, stream);
#if defined(BASALT_HIP)
        if (rep_ep2) {
            moe_sort_ep2_balanced(b.ids, rows, k, g_.n_expert, ep_rank, b.sort_scr, b.bounds, b.tok, b.dst, b.exp,
                                  b.ex_owner, stream);
        } else if (asym_ep2) {
            moe_sort_ep2_asym(b.ids, rows, k, g_.n_expert, m_.tp2_n0_experts(), ep_rank, b.sort_scr, b.bounds, b.tok,
                              b.dst, b.exp, stream);
        } else
#endif
        if (ep_rank >= 0) {
            moe_sort_ep2(b.ids, rows, k, g_.n_expert, ep_rank, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, stream);
        } else {
            if (w.slot_map) {   // a layer with experts in RAM (spill.hpp): its pairs by slot, its RAM experts copied into the staging
                remap_ids(b.ids, pairs, w.slot_map, stream);
                const uint64_t kept = (uint64_t) (g_.n_expert - w.n_spill) * w.expert_stride;
                if (!m_.stage_from_card(l, stream))   // the elastic spill's card copies when the layer has them all
                    cudaMemcpyAsync(w.experts + kept, w.spill_host, (size_t) w.n_spill * w.expert_stride, cudaMemcpyHostToDevice, stream);
                cudaMemsetAsync(w.experts + (uint64_t) g_.n_expert * w.expert_stride, 0, kSlotGuard, stream);   // spill.hpp
            }
            moe_sort(b.ids, rows, k, g_.n_expert, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, stream);
        }
        auto finish_combine = [&](bool out_fp16 = false) {
            if (ep_rank >= 0) {
#if defined(BASALT_HIP)
                const uint32_t* owner = (rep_ep2 || asym_ep2) ? b.ex_owner : nullptr;
                if (out_fp16) {
                    moe_combine_ep2_fp16(reinterpret_cast<const uint16_t*>(b.gu), b.rw, b.ids, rows, k, ep_rank, b.moe,
                                         stream, owner);
                } else {
                    moe_combine_ep2(b.gu, b.rw, b.ids, rows, k, ep_rank, b.moe, stream, owner);
                }
#else
                (void) out_fp16;
                moe_combine_ep2(b.gu, b.rw, b.ids, rows, k, ep_rank, b.moe, stream);
#endif
            } else {
#if defined(BASALT_HIP)
                if (out_fp16) {
                    moe_combine_fp16(reinterpret_cast<const uint16_t*>(b.gu), b.rw, rows, k, b.moe, stream);
                } else {
                    moe_combine(b.gu, b.rw, rows, k, b.moe, stream);
                }
#else
                (void) out_fp16;
                moe_combine(b.gu, b.rw, rows, k, b.moe, stream);
#endif
            }
        };
        if (w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && fp4_shape()) {
            experts_fp4_on(b, w, rows, n_local, ep_rank, stream, fp16_ready, skip_combine);
            return;
        }
        if (w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) {
            experts_mxfp8_on(b, w, rows, n_local, ep_rank, stream, skip_combine);
            return;
        }
#if defined(BASALT_HIP)
        if (w.gu_type == 8 && w.d_type == 8 && n_local <= 1024 && (E % 64) == 0 && (F % 64) == 0) {
            const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
            const bool q8_out_fp16 = !q8_prefill_i8_;
            prefill::q8hip::HipQ8Moe m;
            m.base = w.experts;
            m.stride = w.expert_stride;
            m.up_off = L.up_off;
            m.down_off = L.down_off;
            m.n = n_local;
            m.rows = rows;
            m.E = E;
            m.F = F;
            m.pairs = pairs;
            m.x = b.nrm;
            m.x_fp16 = fp16_ready ? b.xh_qkv : reinterpret_cast<uint16_t*>(b.xq);
            m.x_fp16_ready = fp16_ready;
            m.h_fp16 = reinterpret_cast<uint16_t*>(b.h);
            m.out = b.gu;
            m.out_fp16 = q8_out_fp16 ? reinterpret_cast<uint16_t*>(b.gu) : nullptr;
            m.active_pairs_ub = rep_ep2 ? ((pairs + 1) / 2 + rows) : 0;
            m.bounds = b.bounds;
            m.tok = b.tok;
            m.dst = b.dst;
            m.blk_off = b.blk_off;
            m.gate_softcap = g_.gate_softcap;
            m.up_softcap = g_.up_softcap;
            if (q8_prefill_i8_) {
                prefill::q8hip::run_moe_i8(m, stream);
            } else if (is_q8_fp8_layer(w)) {
                m.x_fp8_ready = fp16_ready;
                m.x_fp16_ready = false;
                if (w.experts_fp8 != nullptr && !w.slot_map && w.n_spill == 0) {
                    m.base = w.experts_fp8;
                    m.stride = w.expert_fp8_stride;
                    m.up_off = (size_t) F * E;
                    m.down_off = (size_t) 2 * F * E;
                    m.weights_fp8 = true;
                }
                prefill::q8hip::run_moe_fp8(m, stream);
            } else {
                prefill::q8hip::run_moe(m, stream);
            }
            if (!skip_combine) finish_combine(q8_out_fp16);
            return;
        }
#endif
        mmq::quantize(b.nrm, b.tok, b.xq, w.gu_type, E, E, pairs, stream);
        mmq::Product p;
        p.w = w.experts;
        p.type = w.gu_type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = w.expert_stride;
        p.n = n_local;
        p.xq = b.xq;
        p.bounds = b.bounds;
        p.ids = b.ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + n_local - 1) / n_local;
        p.dst = b.gu;
        p.ld_dst = 2 * F;
        mmq_ctx.run(p, stream);
        // an NVFP4 expert's {s_gate, s_up, s_down, 0} tail is read in its blob
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        mmq::SwigluForm form;
        form.gate_softcap = g_.gate_softcap;
        form.up_softcap = g_.up_softcap;
        form.row_expert = b.exp;
        form.tail_stride = w.expert_stride;
        const bool nvfp4 = w.gu_type == kTypeNvfp4;
        mmq::swiglu(b.gu, b.h, pairs, F, false, stream, nvfp4 ? (const float*) (w.experts + L.bytes - 16) : nullptr, nullptr, 0,
                    form);
        mmq::quantize(b.h, nullptr, b.xq, w.d_type, F, F, pairs, stream);
        mmq::Product d = p;
        d.w = w.experts + L.down_off;
        d.type = w.d_type;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = b.dst;
        d.dst = b.gu;
        d.ld_dst = E;
        mmq_ctx.run(d, stream);
        if (!skip_combine) finish_combine();
    }

    // The NVFP4 experts on the FP4 block-scaled tensor cores, the weights read once a tile in place: each activation row
    // as two FP4 terms (its rounding and the rounding of the rest, E4M3 scales per 16 under one token scale, about 8 bits;
    // one FP4 term costs KLD 0.0025 -> 0.0041), both through each weight fragment on one fp32 chain. Gate/up from the token
    // planes into H as the softcapped SwiGLU, H rounded per expert tile, then down into the pairs' rows.
    bool fp4_shape() const {
#if defined(BASALT_HIP)
        return g_.n_embd == 2304 && g_.n_ff_exp == 1152 && g_.n_expert <= 1024 &&
               (g_.n_embd % 64) == 0 && (g_.n_ff_exp % 64) == 0;
#else
        return g_.n_embd == 2304 && g_.n_ff_exp == 1152 && g_.n_expert <= 1024;
#endif
    }
    bool is_q8_fp16out_layer(const LayerWeights& w) const {
#if defined(BASALT_HIP)
        return !q8_prefill_i8_ && w.gu_type == 8 && w.d_type == 8 && (g_.n_embd % 64) == 0 &&
               (g_.n_ff_exp % 64) == 0 && g_.n_expert <= 1024;
#else
        (void) w;
        return false;
#endif
    }
    bool is_q8_fp8_layer(const LayerWeights& w) const {
#if defined(BASALT_HIP)
        return !q8_prefill_i8_ && q8_moe_fp8_ && w.gu_type == 8 && w.d_type == 8 &&
               (g_.n_embd % 64) == 0 && (g_.n_ff_exp % 64) == 0 && g_.n_expert <= 1024 &&
               g_.gate_softcap > 0.0f && g_.up_softcap > 0.0f &&
               g_.gate_softcap * g_.up_softcap <= 112.0f;
#else
        (void) w;
        return false;
#endif
    }
    bool is_fp4_fp8_layer(const LayerWeights& w) const {
#if defined(BASALT_HIP)
        return w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && fp4_shape() && fp4_prefill_fp8_ &&
               g_.gate_softcap > 0.0f && g_.up_softcap > 0.0f && g_.gate_softcap * g_.up_softcap <= 112.0f;
#else
        (void) w;
        return false;
#endif
    }
    bool mxfp8_shape() const {
        return (g_.n_embd % 128) == 0 && (g_.n_ff_exp % 128) == 0 && g_.n_expert <= 1024;
    }
    bool is_mxfp8_fp16out_layer(const LayerWeights& w) const {
#if defined(BASALT_HIP)
        return w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape();
#else
        (void) w;
        return false;
#endif
    }
    void experts_mxfp8_on(Bufs& b, const LayerWeights& w, int rows, int n, int ep_rank, cudaStream_t stream,
                          bool skip_combine = false) {
        const int E = g_.n_embd, F = g_.n_ff_exp, k = g_.n_used, pairs = rows * k;
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        mxfp8::plan_blocks(b.bounds, n, b.blk_off, stream);
        mxfp8::quantize_tokens(b.nrm, rows, E, E, b.xq, stream);
        mxfp8::Product gu{};
        gu.base = w.experts;
        gu.stride = w.expert_stride;
        gu.w_off = 0;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.n = n;
        gu.act = b.xq;
        gu.act_rows = rows;
        gu.bounds = b.bounds;
        gu.blk_off = b.blk_off;
        gu.blocks = mxfp8::max_blocks(pairs, n);
        gu.ids = b.tok;
        uint16_t* h16 = reinterpret_cast<uint16_t*>(b.h);
        gu.dst_f16 = h16;
        gu.ld_dst = F;
        gu.swiglu = true;
        gu.gate_softcap = g_.gate_softcap;
        gu.up_softcap = g_.up_softcap;
        mxfp8::run(gu, stream);
        mxfp8::quantize_f16(h16, pairs, F, F, b.xq, stream);
        mxfp8::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.act = b.xq;
        d.act_rows = pairs;
        d.dst_ids = b.dst;
        d.ld_dst = E;
#if defined(BASALT_HIP)
        uint16_t* gu16 = reinterpret_cast<uint16_t*>(b.gu);
        d.dst = nullptr;
        d.dst_f16 = gu16;
        mxfp8::run(d, stream);
        if (!skip_combine) {
            if (ep_rank >= 0) {
                const bool rep_ep2 = m_.tp2_replicated_experts();
                const bool asym_ep2 = m_.tp2_asym_experts();
                const uint32_t* owner = (rep_ep2 || asym_ep2) ? b.ex_owner : nullptr;
                moe_combine_ep2_fp16(gu16, b.rw, b.ids, rows, k, ep_rank, b.moe, stream, owner);
            } else {
                moe_combine_fp16(gu16, b.rw, rows, k, b.moe, stream);
            }
        }
#else
        d.dst = b.gu;
        d.dst_f16 = nullptr;
        mxfp8::run(d, stream);
        if (!skip_combine) {
            if (ep_rank >= 0) moe_combine_ep2(b.gu, b.rw, b.ids, rows, k, ep_rank, b.moe, stream);
            else moe_combine(b.gu, b.rw, rows, k, b.moe, stream);
        }
#endif
    }
    void experts_fp4_on(Bufs& b, const LayerWeights& w, int rows, int n, int ep_rank, cudaStream_t stream,
                        [[maybe_unused]] bool fp16_ready = false, bool skip_combine = false) {
        const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
#if defined(BASALT_HIP)
        const bool use_fp8 = is_fp4_fp8_layer(w);
        const bool rep_ep2 = ep_rank >= 0 && m_.tp2_replicated_experts();
        const bool asym_ep2 = ep_rank >= 0 && m_.tp2_asym_experts();
        const uint32_t* owner = (rep_ep2 || asym_ep2) ? b.ex_owner : nullptr;
        auto finish_combine = [&]() {
            if (ep_rank >= 0) {
                if (use_fp8) {
                    moe_combine_ep2_fp16(reinterpret_cast<const uint16_t*>(b.gu), b.rw, b.ids, rows, g_.n_used, ep_rank,
                                         b.moe, stream, owner);
                } else {
                    moe_combine_ep2(b.gu, b.rw, b.ids, rows, g_.n_used, ep_rank, b.moe, stream, owner);
                }
            } else if (use_fp8) {
                moe_combine_fp16(reinterpret_cast<const uint16_t*>(b.gu), b.rw, rows, g_.n_used, b.moe, stream);
            } else {
                moe_combine(b.gu, b.rw, rows, g_.n_used, b.moe, stream);
            }
        };
        fp4::HipNvfp4Moe m;
        m.base = w.experts;
        m.stride = w.expert_stride;
        m.up_off = L.up_off;
        m.down_off = L.down_off;
        m.tail_off = L.bytes - 16;
        m.n = n;
        m.rows = rows;
        m.E = E;
        m.F = F;
        m.pairs = pairs;
        m.x = b.nrm;
        m.x_fp16 = fp16_ready ? b.xh_qkv : reinterpret_cast<uint16_t*>(b.xq);
        m.x_fp16_ready = use_fp8 ? false : fp16_ready;
        m.x_fp8_ready = use_fp8 ? fp16_ready : false;
        m.h_fp16 = reinterpret_cast<uint16_t*>(b.h);
        m.out = b.gu;
        m.out_fp16 = use_fp8 ? reinterpret_cast<uint16_t*>(b.gu) : nullptr;
        m.active_pairs_ub = rep_ep2 ? ((pairs + 1) / 2 + rows) : 0;
        m.bounds = b.bounds;
        m.tok = b.tok;
        m.dst = b.dst;
        m.blk_off = b.blk_off;
        m.gate_softcap = g_.gate_softcap;
        m.up_softcap = g_.up_softcap;
        m.soa_repacked = w.nvfp4_soa_;
        if (use_fp8) fp4::hip_run_nvfp4_moe_fp8(m, stream);
        else fp4::hip_run_nvfp4_moe(m, stream);
        if (!skip_combine) finish_combine();
#else
        auto finish_combine = [&]() {
            if (ep_rank >= 0) {
                moe_combine_ep2(b.gu, b.rw, b.ids, rows, g_.n_used, ep_rank, b.moe, stream);
            } else {
                moe_combine(b.gu, b.rw, rows, g_.n_used, b.moe, stream);
            }
        };
        fp4::plan_blocks(b.bounds, n, b.tile_off, b.blk_off, stream);
        fp4::quantize_tokens(b.nrm, rows, E, E, b.a4x, b.gsx, stream, true);
        fp4::Product gu;
        gu.base = w.experts;
        gu.stride = w.expert_stride;
        gu.blk_off = b.blk_off;
        gu.blocks = fp4::max_blocks(pairs, n);
        gu.n = n;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.a4 = b.a4x;
        gu.gs = b.gsx;
        gu.bounds = b.bounds;
        gu.ids = b.tok;
        gu.tokens = rows;
        gu.swiglu = true;
        gu.tail_off = L.bytes - 16;
        gu.gate_softcap = g_.gate_softcap;
        gu.up_softcap = g_.up_softcap;
        gu.dst = b.h;
        gu.ld_dst = F;
        gu.two = true;
        fp4::run(gu, stream);
        fp4::quantize(b.h, nullptr, b.bounds, b.tile_off, n, b.a4h, b.gsh, F, F, pairs, stream, true);
        fp4::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.a4 = b.a4h;
        d.gs = b.gsh;
        d.tile_off = b.tile_off;
        d.dst = b.gu;
        d.dst_ids = b.dst;
        d.two = true;
        d.ld_dst = E;
        fp4::run(d, stream);
        if (!skip_combine) finish_combine();
#endif
    }

    InklingModel& m_;
    const Geometry& g_;
    const std::vector<VisitCache>* vc_ = nullptr;
    DsparkHook* ds_ = nullptr;
    cudaStream_t stream_ = nullptr;
    Walk walk_;
    Bufs b_;
    void* mem_ = nullptr;
    cudaEvent_t done_[2] = {};
    mmq::Context mmq_;
    bool tp2_ = false;
    int dev0_ = 0;
#if defined(BASALT_HIP)
    int dev1_ = -1;
    Tp2Comm* comm_ = nullptr;
    cudaStream_t peer_stream_ = nullptr;
    const std::vector<VisitCache>* peer_vc_ = nullptr;
    Bufs b1_;
    void* mem1_ = nullptr;
    cudaEvent_t done_peer_[2] = {};
    std::unique_ptr<mmq::Context> mmq1_;
    Tp2Comm::PrefillArMode ar_mode_ = Tp2Comm::PrefillArMode::Q8;
    bool fp4_prefill_fp8_ = true;
    bool q8_prefill_i8_ = false;
    bool q8_prefill_fp8_proj_ = true;
    bool q8_prefill_fp8_out_ = true;
    bool q8_moe_fp8_ = true;
    bool fp8_router_ = false;
    bool pp2_want_ = true;
    bool pp2_ = false;
    bool pp_init_tried_ = false;
    int pp_cut_cfg_ = 0;
    int pp_cut_ = 25;
    int pp_edge_ = 0;
    int pp_mid_ = 2048;
    int pp_taper_ = 0;
    int pp_min_tokens_ = 4096;
    bool prof_on_ = false;
    int prof_level_ = 0;
    static constexpr int kProfMaxChunks = 32;
    int prof_target_chunk_ = -1;
    std::array<double, 10> prof_s0_bkts_{};
    std::array<double, 10> prof_s1_bkts_{};
    cudaEvent_t prof_bkt_ev0_ = nullptr;
    cudaEvent_t prof_bkt_ev1_ = nullptr;
    cudaEvent_t prof_bkt_ev1_0_ = nullptr;
    cudaEvent_t prof_bkt_ev1_1_ = nullptr;
    cudaEvent_t prof_sync_ev0_ = nullptr;
    cudaEvent_t prof_sync_ev1_ = nullptr;
    cudaEvent_t prof_ev0_[kProfMaxChunks][6] = {};
    cudaEvent_t prof_ev1_[kProfMaxChunks][4] = {};
    std::vector<Buf> pp_live_bufs_;
    std::array<bool, kBufs> pp_is_live_{};
    std::array<int, kBufs> pp_live_last_si_{};
    std::vector<bool> pp_slot_stage0_;
    std::vector<bool> pp_slot_stage1_;
    std::vector<int> pp_s1_slot_last_si_;
    std::vector<int> pp_s1_ds_slots_;
    std::vector<VisitCache> pp_vc0_;
    std::vector<VisitCache> pp_vc1_;
    std::vector<void*> pp_allocs0_;
    std::vector<void*> pp_allocs1_;
    std::array<float*, kDsTargets> pp_ds_s1_tmp_[2] = {};
    int32_t* pp_ds_pos_[2] = {};
    int32_t* pp_ds_dbounds_ = nullptr;
    cudaStream_t p2p_s0_ = nullptr;
    cudaStream_t p2p_s1_ = nullptr;
    cudaStream_t ds_stream_ = nullptr;
    cudaEvent_t ev_s0_done_[2] = {};
    cudaEvent_t ev_s1_done_[2] = {};
    cudaEvent_t ev_s1_mid_[2] = {};
    cudaEvent_t ev_act_sent_[2] = {};
    cudaEvent_t ev_tap_sent_[2] = {};
    cudaEvent_t ev_ds_done_[2] = {};
    cudaEvent_t ev_live_ready_[2][kBufs] = {};
    cudaEvent_t ev_prog_s1_[4] = {};
#endif
};

}  // namespace

std::unique_ptr<PromptRunner> make_prompt(InklingModel& m, const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                                          std::string& err, Tp2Comm* comm, void* peer_stream,
                                          const std::vector<VisitCache>* peer_caches) {
#if defined(BASALT_HIP)
    auto p = std::make_unique<Prompt>(m, caches, dspark, (cudaStream_t) stream, comm, (cudaStream_t) peer_stream, peer_caches);
#else
    (void) comm;
    (void) peer_stream;
    (void) peer_caches;
    auto p = std::make_unique<Prompt>(m, caches, dspark, (cudaStream_t) stream);
#endif
    if (!p->init(err)) return nullptr;
    return p;
}

uint64_t prompt_bytes(const Geometry& g, int kv_heads) {
    Carve c;
    Bufs b;
    carve(c, b, g, kv_heads);
    return (uint64_t) c.at + kMmqSpare;
}

}  // namespace basalt::models::inkling2
