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
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#if defined(BASALT_HIP)
#include "basalt/models/inkling2/tp2_comm.hpp"
#include "basalt/prefill/q8_0_hip.hpp"
#endif
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

constexpr int kChunk = kPromptChunk;       // rows of one chunk forward
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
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
    b.mix = c.take<float>(3 * R * E);
    b.pair = c.take<float>(2 * R * E);
    b.hid = c.take<float>(R * (size_t) g.gate_rank);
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
    b.xq = x.take<uint8_t>(mmq::q8_bytes((int64_t) P, (int64_t) E));
    b.gu = x.take<float>(P * 2 * (size_t) g.n_ff_exp);
    b.h = x.take<float>(P * (size_t) g.n_ff_exp);
    b.moe = b.h;
    // the NVFP4 experts' FP4 planes take xq's place (an NVFP4 layer has no q8_1 rows)
    const size_t a4h = fp4::a4_bytes((int64_t) P, 2 * g.n_ff_exp, (int) g.n_expert), a4x = fp4::token_bytes((int64_t) R, 2 * (int64_t) E);
    if (a4h + 256 + a4x > mmq::q8_bytes((int64_t) P, (int64_t) E)) throw std::logic_error("inkling2 prompt: the FP4 planes outgrow xq");
    b.a4h = b.xq;
    b.a4x = b.xq ? (uint8_t*) b.xq + ((a4h + 255) & ~(size_t) 255) : nullptr;
    // the experts' input rows are rounded from nrm while it is read, so they end before it
    if (c.base && (uint8_t*) b.xq + mmq::q8_bytes((int64_t) P, (int64_t) E) > (uint8_t*) b.nrm)
        throw std::logic_error("inkling2 prompt: the experts' input rows overlap the MLP's normed rows");
    c.at = std::max(end_a, x.at);
#if defined(BASALT_HIP)
    b.xqd = c.take<uint8_t>(std::max<size_t>(
        mmq::q8_bytes((int64_t) R, std::max<int64_t>((int64_t) E, (int64_t) out_dim)),
        (size_t) R * std::max<size_t>(E, out_dim) * sizeof(uint16_t)));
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
          vc_(vc),
          ds_(ds),
          stream_(s),
          tp2_(m.tp2() && comm && peer_s && peer_vc),
          dev0_(m.device()),
          dev1_(m.peer_device()),
          comm_(comm),
          peer_stream_(peer_s),
          peer_vc_(peer_vc) {
        if (const char* e = std::getenv("BASALT_TP2_PREFILL_FP16")) prefill_fp16_ = (e[0] == '1' && e[1] == '\0');
    }
#else
    Prompt(InklingModel& m, const std::vector<VisitCache>& vc, DsparkHook& ds, cudaStream_t s)
        : m_(m), g_(m.geo()), vc_(vc), ds_(ds), stream_(s), dev0_(m.device()) {}
#endif
    ~Prompt() override {
        cudaSetDevice(dev0_);
        if (stream_) cudaStreamSynchronize(stream_);
        for (cudaEvent_t& e : done_)
            if (e) cudaEventDestroy(e);
        if (mem_) cudaFree(mem_);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            if (peer_stream_) cudaStreamSynchronize(peer_stream_);
            for (cudaEvent_t& e : done_peer_)
                if (e) cudaEventDestroy(e);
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
#endif
        return true;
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
        const int chunks = (n + kChunk - 1) / kChunk;
        const int per = (n + chunks - 1) / chunks;
        std::string err;
        int reported = 0, k = 0;
        for (int t0 = 0; t0 < n; t0 += per, ++k) {
            if (r.stop && r.stop()) break;
            const int rows = std::min(per, n - t0);
            if (!chunk(tokens ? tokens + t0 : nullptr, emb ? emb + (size_t) t0 * g_.n_embd : nullptr, rows, pos + t0, err))
                return {model::Status::Error, "inkling2: " + err};
            ds_.note(pos + t0, rows);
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
    bool chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err) {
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
            if (const int k = ds_.slot_of_visit(s.visit); k >= 0)   // the drafter's features: the visit's input rows
                cudaMemcpyAsync(ds_.tap(k), buf(s.hid), (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
            layer(s, rows, pos0);
        }
        if (ds_.on()) {   // and every row's final normed state, then the rows' context keys and values
            MixStates st;
            for (int i = 0; i < walk_.n_blocks; ++i) st.s[st.n++] = buf(walk_.blocks[i]);
            st.s[st.n++] = buf(walk_.final_hid);
            attnres_mix(st, m_.output_query(), 1, rows, 1e-6f, b_.mix, (int64_t) rows * E, stream_);
            bk::rms_norm_rows(b_.mix, m_.output_norm(), rows, E, g_.rms_eps, ds_.tap(kDsTargets - 1), stream_);
            ds_.commit(b_.pos, rows, stream_);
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
            const VisitCache& c0 = vc_[(size_t) v.slot];
            const VisitCache& c1 = (*peer_vc_)[(size_t) v.slot];
            const int kvh = kKvHeads / 2;
            cudaSetDevice(dev0_);
            layer_phase_a(b_, mmq_, w0, c0, s, l, rows, pos0, kvh, stream_);
            cudaSetDevice(dev1_);
            layer_phase_a(b1_, *mmq1_, w1, c1, s, l, rows, pos0, kvh, peer_stream_);
            comm_->allreduce_prefill(b_.o, b1_.o, rows * g_.n_embd, stream_, peer_stream_, prefill_fp16_);
            cudaSetDevice(dev0_);
            layer_phase_b(b_, mmq_, w0, c0, s, l, rows, 0, stream_);
            cudaSetDevice(dev1_);
            layer_phase_b(b1_, *mmq1_, w1, c1, s, l, rows, 1, peer_stream_);
            comm_->allreduce_prefill(b_.moe, b1_.moe, rows * g_.n_embd, stream_, peer_stream_, prefill_fp16_);
            cudaSetDevice(dev0_);
            post_conv(b_.moe, b_.pos, w0.ffn_post_conv, c0.m_ring, b_.resid, rows, buf(b_, s.out), stream_);
            cudaSetDevice(dev1_);
            post_conv(b1_.moe, b1_.pos, w1.ffn_post_conv, c1.m_ring, b1_.resid, rows, buf(b1_, s.out), peer_stream_);
            cudaSetDevice(dev0_);
            return;
        }
#endif
        const LayerWeights& w = m_.layer(l);
        const VisitCache& c = vc_[(size_t) v.slot];
        layer_phase_a(b_, mmq_, w, c, s, l, rows, pos0, kKvHeads, stream_);
        layer_phase_b(b_, mmq_, w, c, s, l, rows, -1, stream_);
        post_conv(b_.moe, b_.pos, w.ffn_post_conv, c.m_ring, b_.resid, rows, buf(b_, s.out), stream_);
    }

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
            const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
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
        attn_gate(b.attn, b.yq, rows, b.q, stream, kv_heads);   // the queries are spent: the gated rows go there
#if defined(BASALT_HIP)
        if ((out_dim % 64) == 0) {
            uint16_t* xh = reinterpret_cast<uint16_t*>(b.xqd);
            prefill::q8hip::f32_to_fp16(b.q, xh, (int64_t) rows * out_dim, stream);
            prefill::q8hip::gemm(xh, w.out, b.o, rows, E, out_dim, stream);
        } else {
            quant(b, b.q, out_dim, rows, 8, stream);
            product(b, mmq_ctx, w.out, E, out_dim, rows, b.o, stream);
        }
#else
        quant(b, b.q, out_dim, rows, 8, stream);
        product(b, mmq_ctx, w.out, E, out_dim, rows, b.o, stream);
#endif
    }

    void layer_phase_b(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w, const VisitCache& c, const Step& s, int l, int rows,
                       int ep_rank, cudaStream_t stream) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const float* hid = buf(b, s.hid);
        const bool boundary = g_.boundary(l);
        // the attention's convolution and the residual: a block's first layer starts a new sum
        post_conv(b.o, b.pos, w.attn_post_conv, c.a_ring, boundary ? nullptr : hid, rows, b.resid, stream);
        // the MLP's input
        MixStates st;
        for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = buf(b, s.blocks[i]);
        if (boundary) st.s[st.n++] = hid;
        st.s[st.n++] = b.resid;
        attnres_mix(st, w.ffn_query, 1, rows, 1e-6f, b.mix, (int64_t) RE, stream);
        if (s.msgs) {
            message(b, s, w, 3, rows, stream);
            controller(b, w, 3, b.mix, b.msg, rows, b.mix, stream);
        }
        bk::rms_norm_rows(b.mix, w.ffn_norm, rows, E, g_.rms_eps, b.nrm, stream);
        experts_on(b, mmq_ctx, w, l, rows, ep_rank, stream);
    }

    // The routed experts of the chunk's normed MLP inputs (nrm) into moe: the router's scores as one product, the pairs
    // sorted by expert, the gate/up and down products per expert in two MMQ launches over the experts in place.
    void experts_on(Bufs& b, mmq::Context& mmq_ctx, const LayerWeights& w, int l, int rows, int ep_rank, cudaStream_t stream) {
        const int E = g_.n_embd, F = g_.n_ff_exp, k = g_.n_used, pairs = rows * k;
        const int n_local = ep_rank >= 0 ? g_.n_expert / 2 : g_.n_expert;
        bk::f32_rows_dot(b.nrm, w.router, b.rlog, rows, g_.n_expert, E, stream);
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = k;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        bk::router_select(b.rlog, w.router_bias, rows, ra, b.ids, b.rw, stream);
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
        auto finish_combine = [&]() {
            if (ep_rank >= 0) moe_combine_ep2(b.gu, b.rw, b.ids, rows, k, ep_rank, b.moe, stream);
            else moe_combine(b.gu, b.rw, rows, k, b.moe, stream);
        };
        if (w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && fp4_shape()) {
            experts_fp4_on(b, w, rows, n_local, ep_rank, stream);
            return;
        }
#if defined(BASALT_HIP)
        if (w.gu_type == 8 && w.d_type == 8 && n_local <= 1024 && (E % 64) == 0 && (F % 64) == 0) {
            const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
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
            m.x_fp16 = reinterpret_cast<uint16_t*>(b.xq);
            m.h_fp16 = reinterpret_cast<uint16_t*>(b.h);
            m.out = b.gu;
            m.bounds = b.bounds;
            m.tok = b.tok;
            m.dst = b.dst;
            m.blk_off = b.blk_off;
            m.gate_softcap = g_.gate_softcap;
            m.up_softcap = g_.up_softcap;
            prefill::q8hip::run_moe(m, stream);
            finish_combine();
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
        finish_combine();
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
    void experts_fp4_on(Bufs& b, const LayerWeights& w, int rows, int n, int ep_rank, cudaStream_t stream) {
        const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        auto finish_combine = [&]() {
            if (ep_rank >= 0) moe_combine_ep2(b.gu, b.rw, b.ids, rows, g_.n_used, ep_rank, b.moe, stream);
            else moe_combine(b.gu, b.rw, rows, g_.n_used, b.moe, stream);
        };
#if defined(BASALT_HIP)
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
        m.x_fp16 = reinterpret_cast<uint16_t*>(b.xq);
        m.h_fp16 = reinterpret_cast<uint16_t*>(b.h);
        m.out = b.gu;
        m.bounds = b.bounds;
        m.tok = b.tok;
        m.dst = b.dst;
        m.blk_off = b.blk_off;
        m.gate_softcap = g_.gate_softcap;
        m.up_softcap = g_.up_softcap;
        fp4::hip_run_nvfp4_moe(m, stream);
        finish_combine();
#else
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
        finish_combine();
#endif
    }

    InklingModel& m_;
    const Geometry& g_;
    const std::vector<VisitCache>& vc_;
    DsparkHook& ds_;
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
    bool prefill_fp16_ = false;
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

uint64_t prompt_bytes(const Geometry& g) {
    Carve c;
    Bufs b;
    carve(c, b, g);
    return (uint64_t) c.at + kMmqSpare;
}

}  // namespace basalt::models::inkling2
