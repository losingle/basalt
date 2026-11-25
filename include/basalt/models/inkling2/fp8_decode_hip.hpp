// include/basalt/models/inkling2/fp8_decode_hip.hpp - Zero-baggage gfx1201 resident FP8 shadow decode kernels
// for Inkling-2-Mini (E=2304, F=1152, 1-GPU & TP2):
//   - Dense QKV + fused decode_prepare epilogue (`proj_fp8` + `proj_fp8_scale`)
//   - Dense OUT + optional #6B direct P2P push (`out_fp8` + `out_fp8_scale`)
//   - 4 Coda MoE layers 20..23 (`experts_fp8`, fixed scale 1/16, fused GU+SwiGLU + DN)
#pragma once

#include "basalt/models/inkling2/kernels.hpp"

#include <cstddef>
#include <cstdint>

#if defined(BASALT_HIP)

namespace basalt::models::inkling2 {

/// Optional `#6B` direct P2P push configuration for `fp8_out_decode_hip` on TP2.
/// When `enabled == true`, each CTA writes both local `o_out` and coalesced P2P payload into `peer_slots[s & 3]`,
/// and the last CTA to finish updates `seq_d`, flushes via `__threadfence_system()`, performs a non-posted P2P ack
/// read, and releases `peer_flag = s` so the subsequent `allreduce_post_attn_{1row,mrow}` skips its push phase.
struct Fp8OutDirectPush {
    bool enabled = false;
    float* peer_slots[4] = {};        ///< peer's uncached `pa1_in[peer][0..3]`
    uint32_t* seq_d = nullptr;        ///< local `pa1_seq_d[rank]` (word 0: monotonic seq)
    uint32_t* done_d = nullptr;       ///< local `pa1_seq_d[rank] + 1` (word 1: CTA arrival counter)
    uint32_t* peer_flag = nullptr;    ///< peer's uncached `pa1_flag[peer]`
    bool use_fp16 = true;             ///< push clamped FP16 payload when `rows >= 2` (rows == 1 always pushes FP32)
};

/// Device scratch bytes required by `fp8_qkv_prep_decode_hip` when `fuse_prep == true`.
/// Must be zero-initialized once at session init; self-resetting after every call (hipGraph replay-safe).
size_t fp8_qkv_prep_scratch_bytes();

/// Scratch bytes required by `fp8_moe_coda_decode_hip` for `cap_entries` expert-token pairs (`[cap_entries][1152]` fp32).
inline size_t fp8_moe_coda_decode_scratch_bytes(int cap_entries) {
    return (size_t) (cap_entries > 0 ? cap_entries : 1) * (size_t) 1152 * sizeof(float);
}

/// Resident FP8 Dense QKV decode (`proj_fp8` + `proj_fp8_scale`) with FP32 activations (`x0`, and `x1`/`x2` when
/// `seg_inputs == true`), supporting both 1-GPU (`ap.kv_heads == 8`, 8664 rows) and TP2 (`ap.kv_heads == 4`, 4332 rows),
/// `rows == 1..16`, sliding-window (`ap.full == false`) and full-attention (`ap.full == true`), FP16 and FP8 KV cache.
/// - When `fuse_prep == true`: computes QKV and fuses `decode_prepare` in the same launch — writes `ap.q`, `ap.r`,
///   `ap.sink`, `ap.k_cache`, `ap.v_cache`, `ap.k_ring`, `ap.v_ring`, AND writes the `Gate` slice into
///   `const_cast<float*>(ap.yq) + r * ap.ldq + off_gate` so `attention_decode`'s `aa.gate` works unchanged.
/// - When `fuse_prep == false`: writes raw FP32 projection outputs into `ap.yq`, `ap.yk`, `ap.yv` (strides `ap.ldq`,
///   `ap.ldk`, `ap.ldv`) so callers can run `decode_prepare` / `attention_window` separately for bisection.
void fp8_qkv_prep_decode_hip(const uint8_t* proj_fp8, const float* proj_fp8_scale,
                             const float* x0, const float* x1, const float* x2, bool seg_inputs,
                             const AttnPrep& ap, int rows, bool fuse_prep, void* prep_scr, void* stream);

/// Resident FP8 Dense OUT decode (`out_fp8` + `out_fp8_scale`, `[2304][out_cols]` where `out_cols == 1536` on TP2
/// or `3072` on 1-GPU) with FP32 gated-attention activations `xo_f32[rows][out_cols]`, `rows == 1..16`.
/// Always writes local FP32 `o_out[rows][2304]`; when `push.enabled == true`, also performs `#6B` direct P2P push.
void fp8_out_decode_hip(const uint8_t* out_fp8, const float* out_fp8_scale,
                        const float* xo_f32, float* o_out, int out_cols, int rows,
                        const Fp8OutDirectPush& push, void* stream);

/// Resident FP8 Coda MoE decode (layers 20..23, `experts_fp8` with fixed weight scale `1.0f / 16.0f`, `E=2304, F=1152`)
/// with FP32 activations `x_f32[rows][2304]`:
///   1. `fp8_moe_gu_swiglu`: paired Gate+Up + inline softcapped SwiGLU -> `h_f32[cap_entries][1152]` in `scratch`
///   2. `fp8_moe_dn`: Down projection (`h_f32` -> `out[cap_entries][2304]`)
/// `grp_ptr_fp8` holds device pointers to each expert's base in `experts_fp8` (Gate @0, Up @F*E, Down @2*F*E).
void fp8_moe_coda_decode_hip(const unsigned long long* grp_ptr_fp8, const int32_t* grp_start,
                             const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                             int cap_groups, int cap_entries, const float* x_f32, void* scratch,
                             float* out, float gate_softcap, float up_softcap, void* stream);

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
