// include/basalt/models/inkling2/kernels.hpp - the Inkling 2 kernels: the block-residual mixes, the loop controllers'
// glue, the attention's short convolutions, clips and caches, attention with a per-query relative bias and sink, the
// post-sublayer convolutions, the experts' plan and sum, and the logit softcap; and the decode window's fused forms of
// them (kernels/glue.cu), which hand the products their inputs as q8_1 blocks.
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory. A row's result never
// depends on how many rows share its call or where it sits among them. `stream` may be null (the call then synchronises).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr int kWidth = 2304;        ///< the hidden width the kernels are built for
constexpr int kHeads = 24;          ///< query heads
constexpr int kKvHeads = 8;         ///< key/value heads
constexpr int kHeadDim = 128;
constexpr int kRel = 16;            ///< relative state per head
constexpr int kExtent = 1024;       ///< distances the relative bias covers (also the window)
constexpr int kConv = 4;            ///< short convolution taps
constexpr int kConvRing = 32;       ///< positions a convolution ring keeps: a window of up to 16 rows and the 3 before it
constexpr int kMaxMix = 6;          ///< states one mix reads: the finished blocks and the partial
constexpr int kDecodeRows = 16;     ///< rows of a decode window's fused kernels (up to 16 decode/batch rows)
constexpr int kMaxStreams = 4;      ///< loop controllers one call runs side by side

/// A layer's fused projection rows, in this order: q, r, gate, sink (read from the query input), k and the key
/// convolution's per-token taps (from the key input), v and its taps (from the value input). A sliding-window layer has no
/// taps (its rows are zero). The outputs land in three row-major arrays: yq [rows][kProjQ], yk and yv [rows][kProjKV].
constexpr int kOffQ = 0, kOffR = 3072, kOffGate = 3456, kOffSink = 6528, kProjQ = 6552;
constexpr int kOffTaps = 1024, kProjKV = 1056;
constexpr int kRowK = kProjQ, kRowV = kProjQ + kProjKV, kProj = kProjQ + 2 * kProjKV;   ///< first rows of the ranges

// ---- block residuals -------------------------------------------------------------------------------------------------

/// The states one mix reads: n of them, state i's row r at s[i] + r * kWidth.
struct MixStates {
    const float* s[kMaxMix] = {};
    int n = 0;
};

/// The block-attention residual: for each row, every state is normed (unweighted RMS, eps), each of the n_q queries
/// (query j at queries + j * kWidth) scores it as q . s / sqrt(kWidth), and out_j = sum_i softmax_i * normed s_i, all in
/// fp32. Output j of row r at out + j * out_stride + r * kWidth.
void attnres_mix(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out, int64_t out_stride,
                 void* stream);

// ---- loop controllers -------------------------------------------------------------------------------------------------

/// out = (1 - tanh f) dest + tanh g msg with [g | f] = up_s . (down_s . [rms(dest) | rms(msg)]) and helpers.
void ctrl_pair_norm(const float* dest, const float* msg, int rows, float* pair, void* stream);
/// out[r] = (1 - tanh(f[r])) dest[r] + tanh(g[r]) msg[r], with gf[r] = [g | f] (2 kWidth). `out` may be `dest`.
void ctrl_blend(const float* dest, const float* msg, const float* gf, int rows, float* out, void* stream);

#if defined(BASALT_HIP)
/// Compute all 4 pass messages at once from `s0`, `s1` and `queries[4][kWidth]`, writing `out[q][rows][kWidth]`
/// and each query's inverse RMS `inv_out[q][rows]` in a single kernel launch.
void msg_mix_all4_inv(const float* s0, const float* s1, const float* queries, int rows, float eps, float* out,
                      int64_t out_stride, float* inv_out, int64_t inv_stride, void* stream);
/// Block-attention residual mix plus inverse RMS per output `inv_out[q][rows]` (`n_q == 1` or `3`).
void attnres_mix_inv(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out,
                     int64_t out_stride, float* inv_out, int64_t inv_stride, void* stream);
/// Fused block-attention residual mix -> RMSNorm -> clamped FP16 (`xh_out[q * fp16_stride + r * kWidth]`),
/// optionally writing unquantized normed FP32 to `f32_out` (for `n_q == 1`, e.g. FFN router input).
void attnres_mix_norm_fp16(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                           const float* n2, int rows, float eps, uint16_t* xh_out, int64_t fp16_stride,
                           float* f32_out, void* stream);
/// Single-pass RMSNorm -> clamped FP16 `xh_out[rows][kWidth]` (and optional FP32 `f32_out`).
void rms_norm_to_fp16(const float* x, const float* norm_w, int rows, float eps, uint16_t* xh_out, float* f32_out,
                      void* stream);
/// Fused attn_gate -> clamped FP16 (`xh_out[rows][out_dim]`).
void attn_gate_to_fp16(const float* attn, const float* yq, int rows, uint16_t* xh_out, void* stream,
                       int kv_heads = kKvHeads);
/// Fused block-attention residual mix -> RMSNorm -> Q8_SoA (`xq_out[q * q_stride + r * kWidth]`, `xd_out[q * d_stride + r * 72]`).
void attnres_mix_norm_q8(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                         const float* n2, int rows, float eps, int8_t* xq_out, int64_t q_stride, uint16_t* xd_out,
                         int64_t d_stride, float* f32_out, void* stream);
/// Single-pass RMSNorm -> Q8_SoA (`xq_out[rows][kWidth]`, `xd_out[rows][72]`, optional `f32_out`).
void rms_norm_to_q8(const float* x, const float* norm_w, int rows, float eps, int8_t* xq_out, uint16_t* xd_out,
                    float* f32_out, void* stream);
/// Fused attn_gate -> Q8_SoA (`xq_out[rows][out_dim]`, `xd_out[rows][out_dim/32]`).
void attn_gate_to_q8(const float* attn, const float* yq, int rows, int8_t* xq_out, uint16_t* xd_out, void* stream,
                     int kv_heads = kKvHeads);
/// Fused block-attention residual mix -> RMSNorm -> row-scaled E4M3 FP8 (`x_fp8[rows][kWidth]`, `x_scale[rows] = amax/448`) + optional `f32_out`.
void attnres_mix_norm_fp8(const MixStates& st, const float* queries, const float* norm_w, int rows, float eps,
                          uint8_t* x_fp8, float* x_scale, float* f32_out, void* stream);
/// Multi-query block-attention residual mix -> RMSNorm -> row-scaled E4M3 FP8 (`n_q == 1` or `3`).
void attnres_mix_norm_fp8(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                          const float* n2, int rows, float eps, uint8_t* x_fp8, int64_t fp8_stride,
                          float* x_scale, int64_t scale_stride, float* f32_out, void* stream);
/// Single-pass RMSNorm -> row-scaled E4M3 FP8 (`x_fp8[rows][kWidth]`, `x_scale[rows]`) + optional `f32_out`.
void rms_norm_to_fp8(const float* x, const float* norm_w, int rows, float eps, uint8_t* x_fp8, float* x_scale,
                     float* f32_out, void* stream);
/// Fused attn_gate -> row-scaled E4M3 FP8 (`x_fp8[rows][out_dim]`, `x_scale[rows]`).
void attn_gate_to_fp8(const float* attn, const float* yq, int rows, uint8_t* x_fp8, float* x_scale, void* stream,
                      int kv_heads = kKvHeads);
/// Fused controller pair-norm + down BF16 WMMA projection: `hid[rows][rank]`.
void ctrl_down_pair_wmma(const float* dest, const float* msg, const float* inv_d, const float* inv_m,
                         const uint16_t* down_w, float* hid, int rows, int rank, void* stream);
/// Fused controller up BF16 WMMA (`gf_w[2*kWidth][rank]`) + fast tanh blend directly into `out` (may alias `dest`).
void ctrl_up_blend(const float* hid, const uint16_t* gf_w, const float* dest, const float* msg, float* out,
                   int rows, int rank, void* stream);
/// Compute softmax mix weights `[8][w_stride]` (`w0[0..3]`, `w1[0..3]`), exact inverse RMS `[4][inv_stride]`, and
/// only stream 3's materialized message `msg3_out[rows][kWidth]` from `s0`, `s1`.
void msg_mix_weights_s3(const float* s0, const float* s1, const float* queries, int rows, float eps, float* w_out,
                        int64_t w_stride, float* inv_out, int64_t inv_stride, float* msg3_out, void* stream);
/// 3-stream fused controller pair-norm + down BF16 WMMA writing `hid_out[j * hid_stride + r * rank]`.
void ctrl_down_3stream_wmma(const float* dest0, const float* dest1, const float* dest2, bool same_dest,
                            const float* bank0, const float* bank1, const float* inv_d, int64_t inv_d_stride,
                            const float* w_msg, int64_t w_stride, const float* inv_m, int64_t inv_m_stride,
                            const uint16_t* down_w0, const uint16_t* down_w1, const uint16_t* down_w2, float* hid_out,
                            int64_t hid_stride, int rows, int rank, void* stream);
/// 3-stream fused controller up BF16 WMMA + inline bank mix blend + RMSNorm directly into clamped FP16 `xh_out`.
void ctrl_up_blend_norm_3stream_fp16(const float* hid, int64_t hid_stride, const uint16_t* gf_w0,
                                     const uint16_t* gf_w1, const uint16_t* gf_w2, const float* dest0,
                                     const float* dest1, const float* dest2, bool same_dest, const float* bank0,
                                     const float* bank1, const float* w_msg, int64_t w_stride, const float* wn0,
                                     const float* wn1, const float* wn2, float eps, uint16_t* xh_out,
                                     int64_t xh_stride, int rows, int rank, void* stream);
/// 3-stream fused controller up BF16 WMMA + inline bank mix blend + RMSNorm directly into row-scaled FP8 `x_fp8`.
void ctrl_up_blend_norm_3stream_fp8(const float* hid, int64_t hid_stride, const uint16_t* gf_w0,
                                    const uint16_t* gf_w1, const uint16_t* gf_w2, const float* dest0,
                                    const float* dest1, const float* dest2, bool same_dest, const float* bank0,
                                    const float* bank1, const float* w_msg, int64_t w_stride, const float* wn0,
                                    const float* wn1, const float* wn2, float eps, uint8_t* x_fp8,
                                    int64_t fp8_stride, float* x_scale, int64_t scale_stride, int rows,
                                    int rank, void* stream);
/// Single-stream fused controller up BF16 WMMA + fast tanh blend + RMSNorm directly into row-scaled FP8 + `f32_out`.
void ctrl_up_blend_norm_fp8(const float* hid, const uint16_t* gf_w, const float* dest, const float* msg,
                            const float* norm_w, float eps, uint8_t* x_fp8, float* x_scale, float* f32_out,
                            int rows, int rank, void* stream);
#endif

// ---- attention ---------------------------------------------------------------------------------------------------------

/// What a visit's attention preparation reads and writes.
struct AttnPrep {
    const float* yq = nullptr;         ///< the projection outputs: row r's at yq + r * ldq, yk + r * ldk, yv + r * ldv
    const float* yk = nullptr;
    const float* yv = nullptr;
    int64_t ldq = kProjQ, ldk = kProjKV, ldv = kProjKV;
    const int32_t* pos = nullptr;      ///< position of each row [rows]
    bool full = false;                 ///< a full-attention layer: per-token taps, log-scaled q and r
    const float* k_conv = nullptr;     ///< the key convolution's static taps [1024][kConv], tap kConv-1 the current token
    const float* v_conv = nullptr;
    const float* q_scale = nullptr;    ///< [kHeads][kHeadDim]
    const float* r_scale = nullptr;    ///< [kHeads][kRel]
    float qk_clip = 22.627417f, rel_clip = 8.f, eps = 1e-6f;
    float log_floor = 8192.f, log_alpha = 0.1f;
    float* k_ring = nullptr;           ///< the convolution inputs of the last kConvRing positions [kConvRing][1024], slot pos % kConvRing
    float* v_ring = nullptr;
    void* k_cache = nullptr;           ///< [cap][kKvHeads][kHeadDim], position p in cell p % cap; fp16 or E4M3 (fp8 set)
    void* v_cache = nullptr;
#if defined(BASALT_HIP)
    float* k_ring_hi = nullptr;        ///< Optional split-KV heads 4..7 conv ring [kConvRing][kv_heads/2 * kHeadDim]
    float* v_ring_hi = nullptr;
    void* k_cache_hi = nullptr;        ///< Optional split-KV heads 4..7 cache [cap][kv_heads/2][kHeadDim]
    void* v_cache_hi = nullptr;
#endif
    int64_t cap = 0;
    bool fp8 = false;                  ///< unit-scale E4M3 codes (keys are clipped and values normed, so they fit)
    float* q = nullptr;                ///< out: the clipped (and scaled) queries [rows][kHeads][kHeadDim]
    float* r = nullptr;                ///< out: the relative states [rows][kHeads][kRel]
    float* sink = nullptr;             ///< out: [rows][kHeads]
    int kv_heads = kKvHeads;           ///< active KV heads (kKvHeads on 1 GPU, kKvHeads/2 on TP2 shard)
};
/// Convolves the window's keys and values (positions before the window read from the rings, below position 0 zero),
/// clips the keys, norms the values, writes both to the cache, and prepares q, r and the sinks. Then the rings take the
/// window's convolution inputs. `rows` <= 8 in a decode window; a prompt chunk passes up to its whole length.
void attn_prepare(const AttnPrep& a, int rows, void* stream);

/// What one attention call reads.
struct AttnArgs {
    const float* q = nullptr;          ///< [rows][kHeads][kHeadDim]
    const float* r = nullptr;          ///< [rows][kHeads][kRel]
    const float* sink = nullptr;       ///< [rows][kHeads]
    const float* rel_table = nullptr;  ///< [kRel][kExtent]: bias(d) = r . table[:, d] for 0 <= d < kExtent
    const int32_t* pos = nullptr;      ///< [rows]
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    int64_t cap = 0;                   ///< the cache's cells (a ring when window is set)
    bool fp8 = false;
    int window = 0;                    ///< > 0: keys at distance < window only (the cache is then a ring of cap >= window + rows)
    float scale = 0.08838834764831845f;
    const float* gate = nullptr;       ///< set: the output is gated by sigmoid(gate[r * gate_ld + h * kHeadDim + d])
    int64_t gate_ld = 0;
    void* q8 = nullptr;                ///< set: the (gated) output also as q8_1 blocks, [rows][kHeads * kHeadDim / 32]
    int kv_heads = kKvHeads;           ///< active KV heads (kKvHeads on 1 GPU, kKvHeads/2 on TP2 shard)
};
/// Bytes of scratch attention_decode needs for `rows` rows over at most `max_keys` keys.
size_t attention_decode_scratch(int rows, int64_t max_keys, int kv_heads = kKvHeads);
/// Pre-initializes per-device dynamic shared memory attributes for attention_decode (safe before HIP graph capture).
void attention_decode_init_device();
/// out[r][h] = sum_j softmax_j(scale q.k_j + bias(pos_r - pos_j)) v_j over the keys at positions <= pos_r (and within the
/// window), with exp(sink[r][h]) beside them in the softmax's denominator. `max_keys` bounds the keys any row reads (it
/// sizes the launch only: a row's keys split in slices fixed by its own key count). `out` may be null when q8 is set.
void attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream);

/// out[r] = attn[r] * sigmoid(yq[r][off_gate..]), the attention output gated by its own row's gate projection.
void attn_gate(const float* attn, const float* yq, int rows, float* out, void* stream, int kv_heads = kKvHeads);

// ---- the sublayers' output convolutions --------------------------------------------------------------------------------

/// conv[r] = (x[r] + sum_j taps[c][j] x[p - 3 + j][c]) / sqrt(kConv + 1) over kWidth channels, positions before the window
/// from `ring` (zero below 0); the ring then takes the window's inputs. Then out[r] = conv[r] + (add ? add[r] : 0).
/// `out` may be `add`.
void post_conv(const float* x, const int32_t* pos, const float* taps, float* ring, const float* add, int rows, float* out,
               void* stream);

// ---- experts -----------------------------------------------------------------------------------------------------------

/// The grouped expert kernel's plan from the router's choices: group g is an expert on the card (its blob at blobs[e], a
/// device address; 0 when it is not on the card) and its entries are the (row, slot) pairs that chose it, in row order;
/// an entry writes row r * k + slot of the output. A pair whose expert is not on the card is left out (the caller
/// supplies its row). ptr [k rows], start [k rows + 2], n_groups [1], dst and tok [k rows]. rows * k <= 1024. With
/// `tally` [n_expert], each expert on the card adds its pairs to its entry (the console's expert map).
void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally = nullptr,
              unsigned long long* rec_blobs = nullptr, int32_t* rec_n = nullptr);
#if defined(BASALT_HIP)
/// Returns the EP2 LPT load-balance bias percentage (`BASALT_EP2_BIAS_PCT`, default 100, range 50..200).
int ep2_bias_pct();
/// Replicated dynamic-balanced EP2 decode planner: counts experts, assigns used experts across ranks 0/1 using
/// greedy LPT (cost 24 + count, deterministic ascending tie-break), writes 512-bit `owner_mask` (16 uint32s), and
/// builds grouped plan containing only `rank`'s owned experts.
void moe_plan_ep2_balanced(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, int rank,
                           unsigned long long* ptr, int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok,
                           uint32_t* owner_mask, void* stream, uint32_t* tally = nullptr,
                           unsigned long long* rec_blobs = nullptr, int32_t* rec_n = nullptr);
/// Fused router (E=2304, N=128 sigmoid + bias top-k, 1..16 rows) and replicated dynamic-balanced EP2 planner.
void router_moe_plan_ep2_balanced(const float* x, const float* gate, const float* bias, int rows, int k, int n_expert,
                                  float weight_scale, const unsigned long long* blobs, int rank, float* logits,
                                  int32_t* ids, float* rw, unsigned long long* ptr, int32_t* start, int32_t* n_groups,
                                  int32_t* dst, int32_t* tok, uint32_t* owner_mask, int32_t* done_cnt, void* stream,
                                  uint32_t* tally = nullptr, unsigned long long* rec_blobs = nullptr,
                                  int32_t* rec_n = nullptr, float moe_tail_tau = 0.0f,
                                  int moe_tail_rank = 5, float moe_singleton_tau = 0.0f,
                                  const uint16_t* gate_bf16 = nullptr);
/// Packs F32 router weights `[n_expert][n_embd]` to BF16 shadow weights `[n_expert][n_embd]` (round-to-nearest-even).
void router_pack_bf16_hip(const float* gate_f32, uint16_t* gate_bf16, int n_expert, int n_embd, void* stream);
#endif
constexpr int kAheadExperts = 8;   ///< the groups of a visit moe_plan records (rec_blobs, rec_n) for the next window
/// Requests into L2 the first `bytes` of each of the *n blobs (moe_plan's record of a visit), 32 blocks each keeping one
/// 128 KiB step in flight: run on a side stream while the glue before the experts runs; reads only.
void expert_read_ahead(const unsigned long long* blobs, const int32_t* n, uint64_t bytes, void* stream);
/// Requests into L2 the first `bytes` of the blobs of the distinct experts among ids[0..n) (blobs[e]: expert e's device
/// address; a guess at a visit's experts), by 16-byte loads over every block: run on a side stream while the attention and the glue
/// before the experts run. Reads only; `sink` (4 bytes) is written on a 2^-32 chance so the loads are kept.
void expert_prefetch(const int32_t* ids, int n, const unsigned long long* blobs, uint64_t bytes, uint32_t* sink, void* stream);
/// y[r] = sum_slot w[r][slot] * out[r * k + slot] in slot order (fp32).
void moe_combine(const float* out, const float* w, int rows, int k, float* y, void* stream);
/// EP2 partial combine: sums only slots owned by `rank` (according to `owner_mask` if set, else `(eid & 1) == rank`).
void moe_combine_ep2(const float* out, const float* w, const int32_t* ids, int rows, int k, int rank, float* y, void* stream,
                     const uint32_t* owner_mask = nullptr);
#if defined(BASALT_HIP)
void moe_combine_fp16(const uint16_t* out_fp16, const float* w, int rows, int k, float* y, void* stream);
void moe_combine_ep2_fp16(const uint16_t* out_fp16, const float* w, const int32_t* ids, int rows, int k, int rank,
                          float* y, void* stream, const uint32_t* owner_mask = nullptr);
#endif

// ---- a decode window's fused glue (kernels/glue.cu): at most kDecodeRows rows --------------------------------------------
//
// A window's rows sit at consecutive positions. Each row's convolutions read the rows before it in the window and the rings
// for the positions before the window, and write the row's own ring slot. The products' inputs come out as q8_1 blocks
// (row r at r * width / 32 blocks of 36 bytes: an fp16 scale and sum, 32 int8).

/// Mixes, then norms: output j is the mix of `st` scored by query j (queries + j * kWidth), or the last state as it is
/// when `queries` is null; then its RMS norm with norm[j] (eps) rounded to q8_1 at q8[j] (skipped when q8[j] is null),
/// and normed rows in fp32 at norm_out_arr[j] when set (or output 0 at norm_out when set). With `mix_out` set the mixes
/// are written there instead (output j's row r at mix_out + j * out_stride + r * kWidth) and nothing is normed.
struct MixNorm {
    MixStates st;
    const float* queries = nullptr;
    const float* norm[3] = {};
    void* q8[3] = {};
    float* norm_out = nullptr;
    float* norm_out_arr[3] = {};
    float eps = 1e-6f;
    float* mix_out = nullptr;
    int64_t out_stride = 0;
    /// set: the attention's older cells (positions lo..kv_pos[0]-1, lo = kv_pos[0] - kv_window + 1 or 0, when there are at
    /// most 256 of them) are requested into L2 before the wait, so the attention after the projections reads them from L2
    const int32_t* kv_pos = nullptr;
    const void* kv_k = nullptr;
    const void* kv_v = nullptr;
    int64_t kv_cap = 0;
    int kv_window = 0;
    int kv_cell = 0;                   ///< bytes of a cell (every key/value head)
    /// set with kv_pos: the convolution rings' entries of the three positions before the window (the attention's key and
    /// value rings, [kConvRing][1024], and the attention output's, [kConvRing][kWidth]) into L2 the same way, whatever
    /// the context
    const float* ring_k = nullptr;
    const float* ring_v = nullptr;
    const float* ring_a = nullptr;
};
/// n_out: 1 to 3, or any number with mix_out (the messages of a whole pass).
void mix_norm(const MixNorm& a, int n_out, int rows, void* stream);

/// Parameters for fusing 128-expert router GEMV + Top-K + EP1/EP2 LPT MoE planner into decode glue kernels (HIP).
/// `done_cnt` must point to at least 2 zero-initialized `int32_t` words (`[0]` router arrival, `[1]` `nrm_ready`
/// arrival; both are self-resetting for hipGraph replay safety).
struct RouterFuseArgs {
    const float* gate = nullptr;                 ///< [128][2304] router weight matrix (F32)
    const float* bias = nullptr;                 ///< [128] optional router bias (F32)
    int k = 8;                                   ///< top-k experts per token (<= 16)
    float weight_scale = 1.f;                    ///< expert routing weight scale
    const unsigned long long* blobs = nullptr;   ///< [128] expert device blob pointers
    int rank = -1;                               ///< -1: 1-GPU (EP1); 0 or 1: TP2 replicated-balanced EP2
    float* logits = nullptr;                     ///< [rows][128] scratch logits
    int32_t* ids = nullptr;                      ///< [rows][k] output selected expert ids
    float* rw = nullptr;                         ///< [rows][k] output normalized weights
    unsigned long long* ptr = nullptr;           ///< [rows*k] grouped plan expert pointers
    int32_t* start = nullptr;                    ///< [rows*k + 2] grouped plan offsets
    int32_t* n_groups = nullptr;                 ///< [1] grouped plan group count
    int32_t* dst = nullptr;                      ///< [rows*k] grouped plan entry -> pair idx
    int32_t* tok = nullptr;                      ///< [rows*k] grouped plan entry -> token idx
    uint32_t* owner_mask = nullptr;              ///< [16] optional EP2 512-bit owner mask
    int32_t* done_cnt = nullptr;                 ///< [2] zero-init CTA arrival counters (self-resetting)
    uint32_t* tally = nullptr;                   ///< [128] optional expert lookup tally
    unsigned long long* rec_blobs = nullptr;     ///< optional read-ahead blobs
    int32_t* rec_n = nullptr;                    ///< optional read-ahead count
    int bias_pct = 0;                            ///< EP2 LPT bias % (<= 0 -> read BASALT_EP2_BIAS_PCT)
    float moe_tail_tau = 0.0f;                   ///< Opt-in MoE tail skip threshold (rank >= moe_tail_rank, w[r] < tau * w[0]; 0=off)
    int moe_tail_rank = 5;                       ///< Minimum 0-based rank eligible for tail/singleton pruning (1..k, default 5)
    float moe_singleton_tau = 0.0f;              ///< Opt-in singleton-only MoE pruning threshold (rows >= 2, cnt==1, rank >= moe_tail_rank; 0=off)
    const uint16_t* gate_bf16 = nullptr;         ///< Optional BF16 shadow router weight [128][2304]
};

/// Up to kMaxStreams loop controllers over the same rows: stream s blends dest[s] with msg[s] (rows at r * kWidth),
/// out = (1 - tanh f) dest + tanh g msg with [g | f] = up_s . (down_s . [rms(dest) | rms(msg)]), then norms the blend with
/// norm[s] (eps) into q8_1 at q8[s] (skipped when q8[s] is null) and fp32 at norm_out_arr[s] (or stream 0 at norm_out) when
/// set. down_s is BF16 [rank][2 kWidth], up_s BF16 [2 kWidth][rank] (the gain rows, then the forget rows). `scratch`:
/// ctrl_scratch_floats. When `fuse_mix` is true, Stage 0 computes `mix_in` (`mix_n_in` inputs: 1 for SWA shared dest or
/// `streams` for Full per-stream dest, writing `mix_in.mix_out` with `mix_in.out_stride`) inline before Stage 1.
/// When `fuse_router` is true (with `streams == 1` on HIP), Stage 4 runs the fused 128-expert router + EP1/EP2 planner
/// directly on GL2-hot `norm_out` without a separate kernel launch.
struct CtrlArgs {
    const float* dest[kMaxStreams] = {};
    const float* msg[kMaxStreams] = {};
    const uint16_t* down[kMaxStreams] = {};
    const uint16_t* up[kMaxStreams] = {};
    const float* norm[kMaxStreams] = {};
    void* q8[kMaxStreams] = {};
    float* norm_out = nullptr;
    float* norm_out_arr[kMaxStreams] = {};
    float* scratch = nullptr;
    int rank = 0;
    float eps = 1e-6f;
    MixNorm mix_in = {};
    int mix_n_in = 0;
    bool fuse_mix = false;
    RouterFuseArgs router = {};
    bool fuse_router = false;
};
size_t ctrl_scratch_floats(int rank);
void controllers(const CtrlArgs& a, int streams, int rows, void* stream);

/// attn_prepare for a decode window: a block per row and key/value head.
void decode_prepare(const AttnPrep& a, int rows, void* stream);

#if defined(BASALT_HIP)
/// Multi-slot batched attention preparation descriptor (up to `kDecodeRows` total rows).
struct BatchAttnPrep {
    AttnPrep base;
    float* k_ring[kDecodeRows] = {};
    float* v_ring[kDecodeRows] = {};
    void* k_cache[kDecodeRows] = {};
    void* v_cache[kDecodeRows] = {};
    int64_t cap[kDecodeRows] = {};
    uint8_t slot_off[kDecodeRows] = {};
    uint8_t slot_of[kDecodeRows] = {};
    uint8_t row_in_slot[kDecodeRows] = {};
};
/// Batched `decode_prepare` across multiple slots in one kernel launch.
void decode_prepare_batch(const BatchAttnPrep& bp, int total_rows, void* stream);

/// Multi-slot batched decode attention descriptor (`n_slots` slots packed into `total_rows <= kDecodeRows`).
struct BatchAttnArgs {
    AttnArgs base;
    const void* k_cache[kDecodeRows] = {};
    const void* v_cache[kDecodeRows] = {};
    int64_t cap[kDecodeRows] = {};
    int64_t max_keys[kDecodeRows] = {};
    uint8_t slot_off[kDecodeRows] = {};
    uint8_t slot_rows[kDecodeRows] = {};
    int n_slots = 0;
};
/// Batched `attention_decode` across `ba.n_slots` (single fused 3D launch when co-resident, else per-slot fallback).
void attention_decode_batch(const BatchAttnArgs& ba, int total_rows, void* scratch, float* out, void* stream);
#endif

/// A decode window's attention from its projections: decode_prepare(pa) then attention_decode(a) into a.q8 (which must be
/// set; a's q, r and sink are pa's outputs), the same bits. A window of up to 3 rows whose keys split in at most 8 slices
/// (max_keys up to 1024) runs as one kernel: a cluster of blocks a row and key/value head prepares, attends and merges.
void attention_window(const AttnPrep& pa, const AttnArgs& a, int rows, int64_t max_keys, void* scratch, void* stream);

/// After the attention's output projection: its convolution over `o` (the ring for the positions before the window) plus
/// the residual (the layer's input `hid`, unless the layer starts a block) into `resid`; then the MLP's input, the mix of
/// the finished blocks (and `hid` when the layer starts a block) and `resid` scored by `query`, normed with `norm` (eps)
/// into q8_1 at `q8` and fp32 at `norm_out`, or the mix as it is at `mix_out` when set (for a loop controller).
struct PostAttn {
    const float* o = nullptr;
    const int32_t* pos = nullptr;
    const float* taps = nullptr;       ///< [kWidth][kConv], tap kConv-1 the current token
    float* ring = nullptr;             ///< the convolution's inputs [kConvRing][kWidth]
    const float* hid = nullptr;
    bool boundary = false;
    float* resid = nullptr;
    const float* blocks[kMaxMix] = {};
    int n_blocks = 0;
    const float* query = nullptr;
    const float* norm = nullptr;
    float eps = 1e-6f;
    void* q8 = nullptr;
    float* norm_out = nullptr;
    float* mix_out = nullptr;
};
void post_attn(const PostAttn& a, int rows, void* stream);
#if defined(BASALT_HIP)
/// Single-GPU fused 64-CTA `post_attn` + 128-expert router + EP1 `moe_plan` (`a.mix_out` must be null, `a.norm_out` set).
/// CTAs `0..rows-1` compute `post_attn` + `a.norm_out` (SCOPE_AGENT) + optional `a.q8`, while CTAs `rows..63` preload
/// their 2 router rows into VGPRs; then all 64 CTAs compute router logits + last-CTA Top-K / EP1 plan.
void post_attn_router_hip(const PostAttn& a, const RouterFuseArgs& r, int rows, void* stream);
#endif

/// The experts' sum of each row (w[r][slot] * rows[r * k + slot], slot order), its convolution (the ring for the positions
/// before the window) plus `resid` into `out`.
struct MoeFinish {
    const float* rows = nullptr;       ///< [rows][k][kWidth]
    const float* w = nullptr;          ///< [rows][k]
    int k = 0;
    const int32_t* pos = nullptr;
    const float* taps = nullptr;
    float* ring = nullptr;
    const float* resid = nullptr;
    float* out = nullptr;
    float* tap = nullptr;              ///< set: the output rows also here (the drafter's copy of the next visit's input)
};
void moe_finish(const MoeFinish& a, int rows, void* stream);
#if defined(BASALT_HIP)
/// Single-GPU fused `moe_finish(mf)` + next-visit `mix_norm(mn)` (1 block/row, 768 threads).
/// Any `mn.st.s[i]` matching `mf.out` reads the in-register `moe_finish` output directly (also written to `mf.out`/`mf.tap`).
/// Supports `n_out` in [1, 3] with `mn.q8[q]` and/or `mn.norm_out_arr[q]` (or `mn.norm_out` for q == 0), or `mn.mix_out`.
void moe_finish_mix_norm_hip(const MoeFinish& mf, const MixNorm& mn, int n_out, int rows, void* stream);
#endif
/// Decode post-conv + residual after an external EP2 AllReduce has already produced `moe_full` [rows][kWidth].
void moe_post_conv_decode(const float* moe_full, const int32_t* pos, const float* taps, float* ring, const float* resid,
                          int rows, float* out, float* tap, void* stream);

// ---- head --------------------------------------------------------------------------------------------------------------

/// x = cap * tanh(x / cap) over rows of n values (row stride ld).
void softcap(float* x, int rows, int n, int64_t ld, float cap, void* stream);

}  // namespace basalt::models::inkling2
