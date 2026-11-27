// src/models/inkling2/model.hpp - a loaded Inkling 2 pack: every weight on the main card (the projections of a layer fused
// into one Q8_0 matrix, the experts of a layer in one run of blobs at a stride of whole blocks, the head rounded to Q8_0 as
// it loads), the token embedding in mapped host memory.
#pragma once

#include "basalt/core/kv_pool.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/model/adapter.hpp"
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/pack.hpp"
#include "models/inkling2/spill.hpp"
#include "models/inkling2/vision_encoder.hpp"   // [vision]

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {

constexpr int64_t kDefaultContext = 8192;

/// The four loop controllers of a core layer: the query, key, value and MLP inputs' messages.
constexpr int kStreams = 4;

struct LayerWeights {
    uint8_t* proj = nullptr;                 ///< Q8_0 [kProj][n_embd]: q, r, gate, sink, k, k taps, v, v taps
    uint8_t* out = nullptr;                  ///< Q8_0 [n_embd][3072]
#if defined(BASALT_HIP)
    uint8_t* proj_fp8 = nullptr;             ///< Pre-quantized E4M3 [kProj or kProj/2][n_embd]
    float* proj_fp8_scale = nullptr;         ///< Per-row FP32 scales [kProj or kProj/2]
    uint8_t* out_fp8 = nullptr;              ///< Pre-quantized E4M3 [n_embd][out_dim]
    float* out_fp8_scale = nullptr;          ///< Per-row FP32 scales [n_embd]
    void* proj_q8_soa = nullptr;             ///< Lossless SoA Q8_0 [kProj or kProj/2][n_embd] for decode
    void* out_q8_soa = nullptr;              ///< Lossless SoA Q8_0 [n_embd][out_dim] for decode
    uint8_t* proj_fp8_full = nullptr;        ///< Full-width E4M3 [kProj][n_embd] for PP2 prefill
    float* proj_fp8_scale_full = nullptr;    ///< Per-row FP32 scales [kProj]
    uint8_t* out_fp8_full = nullptr;         ///< Full-width E4M3 [n_embd][3072] for PP2 prefill
    float* out_fp8_scale_full = nullptr;     ///< Per-row FP32 scales [n_embd]
    const float* q_clip_full = nullptr;      ///< Full [kHeads * kHeadDim] clips for PP2 prefill
    const float* r_clip_full = nullptr;      ///< Full [kHeads * kRel] clips for PP2 prefill
    const float* k_conv_full = nullptr;      ///< Full [1024 * kConv] conv taps for PP2 prefill
    const float* v_conv_full = nullptr;      ///< Full [1024 * kConv] conv taps for PP2 prefill
    uint8_t* experts_fp8 = nullptr;          ///< Pre-quantized E4M3 MoE experts (gate, up, down) for Q8_0 layers
    size_t expert_fp8_stride = 0;            ///< 3 * F * E bytes per expert
    unsigned long long* blob_table_fp8 = nullptr;   ///< device [n_expert]: each expert's address in `experts_fp8`
    bool nvfp4_soa_ = false;                 ///< true when NVFP4 experts were repacked in-place to gfx1201 SoA layout
    uint16_t* router_bf16 = nullptr;         ///< Optional BF16 shadow router weight [n_expert][n_embd]
#endif
    const float* attn_norm = nullptr;        ///< sliding-window layers
    const float* q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr;   ///< full layers
    const float* q_clip = nullptr, *r_clip = nullptr, *rel_table = nullptr;
    const float* k_conv = nullptr, *v_conv = nullptr, *attn_post_conv = nullptr, *ffn_post_conv = nullptr;
    const float* attn_query = nullptr;       ///< [1 or 3][n_embd]; null on layer 0
    const float* ffn_query = nullptr;
    const float* ffn_norm = nullptr;
    const float* router = nullptr;           ///< F32 [n_expert][n_embd]
    const float* router_bias = nullptr;
    uint8_t* experts = nullptr;              ///< n_expert blobs, expert e's at experts + e * expert_stride
    int gu_type = 0, d_type = 0;
    size_t blob_bytes = 0;
    size_t expert_stride = 0;                ///< blob_bytes rounded up to whole blocks of its type and 16 bytes
    unsigned long long* blob_table = nullptr;   ///< device [n_expert]: each expert's blob address (its RAM copy's when it spilled)
    int n_spill = 0;                         ///< experts in RAM (spill.hpp): the layer's last slots
    const int32_t* slot_map = nullptr;       ///< device [n_expert]: each expert's slot in `experts`; null: the expert's own
    const uint8_t* spill_host = nullptr;     ///< the RAM experts' blobs in slot order (pinned, mapped), null without a spill
    const float* msg_query = nullptr;        ///< core layers: [kStreams][n_embd]
    const uint16_t* ctrl_down[kStreams] = {};   ///< BF16 [gate_rank][2 n_embd]
    const uint16_t* ctrl_gf[kStreams] = {};     ///< BF16 [2 n_embd][gate_rank]: the gain rows, then the forget rows
};

struct SharedPromptState;

class InklingModel final : public model::LoadedModel {
public:
    InklingModel();
    ~InklingModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint8_t* head() const { return head_; }              ///< Q8_0 [n_vocab][n_embd]
    const uint16_t* embedding() const { return embd_dev_; }    ///< BF16 [n_vocab][n_embd], mapped host memory
    const float* embed_norm() const { return embed_norm_; }
    const float* output_norm() const { return output_norm_; }
    const float* output_query() const { return output_query_; }
    /// [core layers][kStreams][n_embd]: every core layer's message queries, layer loop_start first
    const float* msg_queries() const { return msg_queries_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    bool cache_fp8() const { return fp8_; }
#if defined(BASALT_HIP)
    bool tp2() const { return tp2_; }
    bool tp2_replicated_experts() const { return tp2_rep_experts_; }
    int tp2_n0_experts() const { return tp2_n0_experts_; }
    int tp2_n1_experts() const { return tp2_n1_experts_; }
    bool tp2_asym_experts() const { return tp2_ && !tp2_rep_experts_ && tp2_n0_experts_ != pack_.geo.n_expert / 2; }
    int tp2_expert_owner(int e) const {
        if (!tp2_ || tp2_rep_experts_) return -1;
        return tp2_asym_experts() ? (e < tp2_n0_experts_ ? 0 : 1) : (e & 1);
    }
    int tp2_expert_local_slot(int e) const {
        if (!tp2_ || tp2_rep_experts_) return e;
        return tp2_asym_experts() ? (e < tp2_n0_experts_ ? e : e - tp2_n0_experts_) : (e >> 1);
    }
    bool pp2_prefill_ready() const { return pp2_prefill_ready_; }
    uint64_t vision_room() const { return vision_room_; }
    int peer_device() const { return peer_device_; }
    const LayerWeights& peer_layer(int l) const { return peer_layers_[(size_t) l]; }
    const uint8_t* head_peer() const { return head_peer_; }
    const void* head_q8_soa() const { return head_q8_soa_; }
    const void* head_peer_q8_soa() const { return head_peer_q8_soa_; }
    const void* head_q8_p() const { return head_q8_p_; }
    const void* head_peer_q8_p() const { return head_peer_q8_p_; }
    const void* head_2bit() const { return head_2bit_; }
    const void* head_peer_2bit() const { return head_peer_2bit_; }
    int64_t head_v0() const { return head_v0_; }
    int64_t head_v1() const { return head_v1_; }
    const uint16_t* embedding_peer() const { return embd_dev_peer_; }
    const float* embed_norm_peer() const { return embed_norm_peer_; }
    const float* output_norm_peer() const { return output_norm_peer_; }
    const float* output_query_peer() const { return output_query_peer_; }
    const float* msg_queries_peer() const { return msg_queries_peer_; }
#endif
    int cards() const {
#if defined(BASALT_HIP)
        return tp2_ ? 2 : 1;
#else
        return 1;
#endif
    }
    int card_device(int card) const {
#if defined(BASALT_HIP)
        return card == 0 ? device_ : peer_device_;
#else
        (void) card;
        return device_;
#endif
    }
    /// Card `card`'s KV pool: the full visits' cells of every session on it (the drafter's full layers on the main card).
    core::KvPool& kv_pool(int card) { return kv_pool_[card]; }
    const core::KvPool& kv_pool(int card) const { return kv_pool_[card]; }
    bool cache_int8() const { return int8_; }
    /// [vision] The image encoder: staged with --vision, else it refuses pictures. One per model; ENC runs between requests.
    ImageEncoder& encoder() const { return vis_; }
    const DsparkWeights* dspark() const { return dspark_.get(); }   // DSPARK HOOK: null without a drafter or with --spec 1
    /// Whether expert e of layer l is on the card (every one, unless the context asked for made some spill to RAM).
    bool on_card(int l, int e) const {
        return spill_.slot.empty() || spill_.slot[(size_t) l].empty() ||
               spill_.slot[(size_t) l][(size_t) e] < geo().n_expert - spill_.n_spill[(size_t) l] ||
               (!copy_.empty() && copy_[(size_t) l * geo().n_expert + e]);
    }
    /// The elastic spill: the experts the asked context sent to RAM come back to the card as copies while its caches back
    /// only the positions in use. On with a spill the context made (not --expert-cache) and a context above the elastic
    /// KV's base (core/elastic_kv.hpp).
    bool elastic() const { return elastic_; }
    /// Copies RAM experts to the card, the most routed first, while `keep_free` bytes stay free; their blob table entries
    /// point at the copies (decode reads them there; a prompt chunk's staging is unchanged). Bytes copied.
    uint64_t promote(uint64_t keep_free);
    /// Sends copies back, the least routed first, until at least `bytes` are freed: their entries point at RAM again (on
    /// `stream`, which is waited for before the copies are freed). Bytes freed.
    uint64_t demote(uint64_t bytes, void* stream);
    int64_t promoted() const { return n_copy_; }
    /// A prompt chunk's staging of layer l's RAM experts from their card copies, when every one has a copy (false: none
    /// issued; the caller copies them from RAM).
    bool stage_from_card(int l, void* stream) const;
    const SpillPlan& spill() const { return spill_; }
    std::shared_ptr<SharedPromptState>& shared_prompt_slot() { return shared_prompt_; }

private:
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                 float* dst = nullptr, int target_dev = -1, uint64_t slice_off = 0, uint64_t slice_floats = 0);
    uint16_t* small_bf16(const std::string& name, uint64_t values, core::LoadPlan& reads, int file, std::string& err,
                         uint16_t* dst = nullptr, int target_dev = -1);
    /// Every layer's experts, the ones `spill_` sends to RAM there; their bytes on the card into `experts`.
    model::Result load_experts(core::LoadPlan& reads, int file, uint64_t& experts);

    Pack pack_;
    model::ModelDesc desc_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;                 ///< every device allocation, freed with the model
#if defined(BASALT_HIP)
    bool tp2_ = false;
    bool tp2_rep_experts_ = false;
    int tp2_n0_experts_ = 0;
    int tp2_n1_experts_ = 0;
    bool pp2_prefill_ready_ = false;
    uint64_t vision_room_ = 0;
    int peer_device_ = -1;
    std::vector<LayerWeights> peer_layers_;
    std::vector<void*> peer_dev_;
    std::vector<uint8_t*> full_out_tmp_;
    uint8_t* head_peer_ = nullptr;
    void* head_q8_soa_ = nullptr;
    void* head_peer_q8_soa_ = nullptr;
    void* head_q8_p_ = nullptr;
    void* head_peer_q8_p_ = nullptr;
    void* head_2bit_ = nullptr;
    void* head_peer_2bit_ = nullptr;
    int64_t head_v0_ = 0, head_v1_ = 0;
    uint16_t* embd_dev_peer_ = nullptr;
    const float* embed_norm_peer_ = nullptr;
    const float* output_norm_peer_ = nullptr;
    const float* output_query_peer_ = nullptr;
    float* msg_queries_peer_ = nullptr;
#endif
    uint8_t* head_ = nullptr;
    uint16_t* embd_host_ = nullptr;          ///< pinned, mapped
    uint16_t* embd_dev_ = nullptr;           ///< its device address
    const float* embed_norm_ = nullptr;
    const float* output_norm_ = nullptr;
    const float* output_query_ = nullptr;
    float* msg_queries_ = nullptr;
    model::LoadRequest flags_;
    int device_ = 0, fd_ = -1;
    bool fp8_ = false, int8_ = false;
    int64_t ctx_ = kDefaultContext;
    core::KvPool kv_pool_[2];
    mutable ImageEncoder vis_;   // [vision]
    std::unique_ptr<DsparkWeights> dspark_;   // DSPARK HOOK
    // the spill (spill.hpp): each spilled layer's reserved range and its own backing, the staging they share, the RAM copies
    struct Range {
        uint8_t* va = nullptr;
        uint64_t bytes = 0, own = 0;
        unsigned long long handle = 0;
    };
    SpillPlan spill_;
    std::vector<Range> ranges_;
    std::vector<unsigned long long> staging_;   ///< granule-sized pieces (the driver maps whole allocations only)
    uint8_t* spill_host_ = nullptr;
    // the elastic spill: the RAM experts the most routed first, each one's card copy (null: none) and mapped RAM address
    bool elastic_ = false;
    std::vector<std::pair<int32_t, int32_t>> spill_order_;
    std::vector<void*> copy_;
    std::vector<unsigned long long> host_addr_;
    int64_t n_copy_ = 0;
    std::vector<int> layer_copies_;   ///< [layer] RAM experts with a card copy
    std::shared_ptr<SharedPromptState> shared_prompt_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err);

/// The device bytes a session takes for `context` positions (fp8: one byte a cached value).
uint64_t session_bytes(const Geometry& g, int64_t context, bool fp8, int kv_heads = 8);

/// The KV pool bytes of one session's full-attention caches at `positions` positions (`kv_heads` heads, granule `gran`).
uint64_t pool_bytes(const Geometry& g, int64_t positions, bool fp8, bool int8, uint64_t gran, int kv_heads = 8);

/// The device bytes a single slot's KV caches and per-slot decode state take (excluding shared prompt/session-0 state).
/// Set `include_full_kv = false` to exclude full-attention KV caches managed by KvPool.
uint64_t session_slot_bytes(const Geometry& g, const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                            int gpu, bool include_full_kv = true);

/// The device bytes allocated once for shared prompt / Session-0 buffers (not multiplied by session count).
uint64_t session_shared_bytes(const Geometry& g, const Pack& pack, bool fp8, bool tp2, bool has_dspark, int gpu);

/// Total device bytes reserved on `gpu` for `n_sessions` sessions at `context`.
uint64_t session_total_bytes(const Geometry& g, const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                             size_t n_sessions, int gpu);

/// Residual GPU memory reserved during attach() shadow allocations for subsequent Session::prepare().
uint64_t post_attach_reserve_bytes(const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                                   size_t n_sessions, int gpu);

/// Estimated split-KV shadow headroom required per card for PP2 full-width prefill.
uint64_t pp2_kv_headroom_bytes(const Geometry& g, int64_t context, bool fp8, bool tp2);

}  // namespace basalt::models::inkling2
