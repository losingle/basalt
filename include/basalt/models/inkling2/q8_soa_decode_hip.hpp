// include/basalt/models/inkling2/q8_soa_decode_hip.hpp - Zero-KLD gfx1201 SoA Q8_0 dense decode specialist
// kernels for Inkling-2-Mini (E=2304, kHeads=24 (12/card), kKvHeads=8 (4/card), kHeadDim=128):
//   - Load-time lossless AoS Q8_0 -> SoA repack (`qs[n_out][n_in]` int8 + `d[n_out][n_in/32]` fp16)
//   - Dense QKV + fused decode_prepare epilogue (`proj_q8_soa` x `block_q8_1` xq[0..2])
//   - Dense OUT + optional #6B direct P2P push (`out_q8_soa` x `block_q8_1` xo)
//   - LM Head scatter + fused softcap (`head_q8_soa` x `block_q8_1` x_q8_1)
#pragma once

#include "basalt/models/inkling2/kernels.hpp"

#include <cstddef>
#include <cstdint>

#if defined(BASALT_HIP)

namespace basalt::models::inkling2 {

/// Byte offset of the contiguous FP16 scale plane `uint16_t d[n_out][n_in / 32]` inside a SoA Q8_0 buffer
/// (256-byte aligned after `int8_t qs[n_out][n_in]`).
inline size_t q8_0_soa_d_offset(int n_out, int n_in) {
    if (n_out <= 0 || n_in <= 0 || (n_in % 32) != 0) return 0;
    const size_t qs_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
    return (qs_bytes + 255u) & ~static_cast<size_t>(255u);
}

/// Total device bytes required for a lossless SoA Q8_0 buffer storing `[n_out, n_in]` weights (`n_in % 32 == 0`):
/// 16B/256B-aligned `int8_t qs[n_out][n_in]` followed by `uint16_t d[n_out][n_in / 32]` (exact FP16 scales).
inline size_t q8_0_soa_bytes(int n_out, int n_in) {
    if (n_out <= 0 || n_in <= 0 || (n_in % 32) != 0) return 0;
    const size_t d_off = q8_0_soa_d_offset(n_out, n_in);
    const size_t d_bytes =
        static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32) * sizeof(uint16_t);
    return (d_off + d_bytes + 255u) & ~static_cast<size_t>(255u);
}

/// Lossless load-time repack of an AoS `block_q8_0` matrix `[n_out, n_in]` (`n_in % 32 == 0`, 34 B / 32 weights)
/// into a separate SoA buffer (`q8_0_soa_bytes(n_out, n_in)` bytes). Original `src_q8_0` is untouched.
void q8_0_repack_soa_hip(const void* src_q8_0, void* dst_soa, int n_out, int n_in, void* stream);

/// Optional `#6B` direct P2P push configuration for `q8_soa_out_decode_hip` on TP2 (fields mirror
/// `Tp2Comm::DirectPushTargets`). When `enabled == true`, each CTA writes local `o_out` and coalesced P2P
/// payload (`FP16` when `rows > 1 && decode_fp16`, `FP32` when `rows == 1`) straight into `peer_pa1_in[s & 3]`,
/// and the last CTA updates `pa1_seq_d`, flushes via `__threadfence_system()`, performs a non-posted P2P ack
/// read (`peer_tail[s & 3]` if non-null, else computed tail), and releases `peer_pa1_flag = s`.
struct Q8SoaOutDirectPush {
    bool enabled = false;
    float* peer_pa1_in[4] = {};        ///< peer's 4 uncached P2P receive slots (`pa1_in[1 - rank][0..3]`)
    const uint32_t* peer_tail[4] = {}; ///< optional non-posted P2P read-back ack addresses for each slot
    uint32_t* pa1_seq_d = nullptr;     ///< local sequence counter (`pa1_seq_d[rank]`)
    uint32_t* pa1_done_d = nullptr;    ///< local CTA arrival counter (`pa1_seq_d[rank] + 1`)
    uint32_t* peer_pa1_flag = nullptr; ///< peer release flag (`pa1_flag[1 - rank]`)
    bool decode_fp16 = true;           ///< push clamped FP16 payload when `rows > 1` (`rows == 1` always FP32)
};

/// Device scratch bytes required by `q8_soa_qkv_prep_decode_hip` when `fuse_prep == true`.
/// Must be zero-initialized once at session init; self-resetting after every call (`hipGraph` replay-safe).
size_t q8_soa_qkv_prep_scratch_bytes();

/// Lossless SoA `Q8_0` Dense QKV decode (`proj_q8_soa`) with standard `block_q8_1` activations (`xq0`, plus
/// `xq1`/`xq2` when `seg_inputs == true`), supporting both 1-GPU (`ap.kv_heads == 8`, 8664x2304) and TP2
/// (`ap.kv_heads == 4`, 4332x2304), `rows == 1..16`, sliding-window (`ap.full == false`) and full-attention
/// (`ap.full == true`), FP16 and FP8 KV cache.
/// - When `fuse_prep == true`: fuses `decode_prepare` in the epilogue — writes `ap.q`, `ap.r`, `ap.sink`,
///   `ap.k_cache`, `ap.v_cache`, `ap.k_ring`, `ap.v_ring`, AND writes the `Gate` slice into
///   `const_cast<float*>(ap.yq) + r * ap.ldq + off_gate` so `attention_decode`'s `aa.gate` works unchanged.
/// - When `fuse_prep == false`: writes raw FP32 projection outputs into `ap.yq`, `ap.yk`, `ap.yv` (strides
///   `ap.ldq`, `ap.ldk`, `ap.ldv`) for bisection against `native_q8_0_mmvq` + `decode_prepare`.
void q8_soa_qkv_prep_decode_hip(const void* proj_q8_soa,
                                const void* xq0, const void* xq1, const void* xq2, bool seg_inputs,
                                const AttnPrep& ap, int rows, bool fuse_prep, void* prep_scr, void* stream);

/// Lossless SoA `Q8_0` Dense OUT decode (`out_q8_soa`, `[2304][out_cols]` where `out_cols == 1536` on TP2 or
/// `3072` on 1-GPU) with standard `block_q8_1` gated-attention activations `xo_q8_1[rows][out_cols/32]`,
/// `rows == 1..16`. Always writes local FP32 `o_out[rows][2304]`; when `push.enabled == true`, also performs
/// `#6B` direct P2P push into `push.peer_pa1_in[s & 3]` and releases `push.peer_pa1_flag`.
void q8_soa_out_decode_hip(const void* out_q8_soa, const void* xo_q8_1, float* o_out,
                           int out_cols, int rows, const Q8SoaOutDirectPush& push, void* stream);

/// Lossless SoA Q8_0 LM Head decode + fused softcap + coalesced P2P/local scatter (`ncols == 1..16`).
/// Caps grid via `BASALT_Q80_MMA_MAX_GRID` (default 512 on HIP) so `card2` never hits `0x29`.
void q8_soa_head_scatter_decode_hip(const void* head_q8_soa, const void* x_q8_1, float* dst,
                                    int n_in, int n_out, int ncols, float softcap,
                                    int dst_stride, int dst_off, void* stream);

/// Packed top-6 + low-2 bit-plane layout bytes for lossless two-stage Q8_0 LM head (`n_in % 256 == 0`).
inline size_t q8_0_bitplane_bytes(int n_out, int n_in) {
    auto a256 = [](size_t b) { return (b + 255u) & ~static_cast<size_t>(255u); };
    const size_t n = static_cast<size_t>(n_out);
    const size_t k = static_cast<size_t>(n_in);
    return a256(n * (k / 2u)) + a256(n * (k / 4u)) + a256(n * (k / 4u)) +
           a256(n * (k / 32u) * sizeof(uint16_t));
}

/// Packs SoA `Q8_0` (`head_q8_soa`) into bit-planes `[nib | top2 | low2 | d]` for two-stage exact LM head.
void q8_0_pack_bitplane_hip(const void* head_q8_soa, void* dst_q8_p, int n_out, int n_in, void* stream);

/// Device scratch bytes required by `q8_soa_head_two_stage_decode_hip` (`n_out` rows, `n_in % 256 == 0`, `max_cols <= 16`).
size_t q8_soa_head_two_stage_scratch_bytes(int n_out, int n_in, int max_cols);

/// Lossless Exact Two-Stage Q8_0 LM Head (`ncols == 1..16`, `top_k <= 64`, `BASALT_TWO_STAGE_HEAD`):
///   - Stage 1 reads `d + nib + top2` (top-6 bits) of every row, computes exact interval `[lo, hi]`, keeps all
///     rows with `hi >= kth_lo` (where `k = min(max(top_k, 1), 64)` locally per shard), writes `-inf` for
///     pruned rows directly into `dst`, and rescores+softcaps surviving rows with exact `low2` in Stage 2.
///   - When `top_k <= 0 || top_k > 64` (full logits / logprobs), falls back to exact `q8_soa_head_scatter_decode_hip`.
void q8_soa_head_two_stage_decode_hip(const void* head_q8_p, const void* head_q8_soa, const void* x_q8_1,
                                      float* dst, int n_in, int n_out, int ncols, int top_k, float softcap,
                                      int dst_stride, int dst_off, void* scratch, void* stream);

/// Packed 2-bit screened weight table bytes for opt-in Flash 2-Bit Screened LM Head (`n_in % 256 == 0`).
inline size_t q8_0_screen_2bit_bytes(int n_out, int n_in) {
    auto a256 = [](size_t b) { return (b + 255u) & ~static_cast<size_t>(255u); };
    const size_t n = static_cast<size_t>(n_out);
    const size_t k = static_cast<size_t>(n_in);
    return a256(n * (k / 4u)) + a256(n * (k / 32u) * sizeof(uint16_t));
}

/// Packs SoA `Q8_0` (`head_q8_soa`) into symmetric 2-bit codes `{-3, -1, +1, +3}` + FP16 block scales.
void q8_0_pack_screen_2bit_hip(const void* head_q8_soa, void* dst_2bit, int n_out, int n_in, void* stream);

/// Device scratch bytes required by `q8_soa_head_screen_decode_hip` (`n_out` rows, `n_in % 256 == 0`, `max_cols <= 16`).
size_t q8_soa_head_screen_scratch_bytes(int n_out, int n_in, int max_cols);

/// Opt-in Flash 2-Bit Screened LM Head (`ncols == 1..16`, `BASALT_FLASH_SCREEN_HEAD=1`):
/// Scores all `n_out` local rows using 2-bit copy (`head_2bit`), writes softcapped approx logits to `dst`,
/// then rescores every row within `margin` (default `4.0f`) of the local `min(max(top_k > 0 ? top_k : 64, 1), 64)`-th
/// best approx logit using exact `head_q8_soa` + softcap.
void q8_soa_head_screen_decode_hip(const void* head_2bit, const void* head_q8_soa, const void* x_q8_1,
                                   float* dst, int n_in, int n_out, int ncols, int top_k, float margin,
                                   float softcap, int dst_stride, int dst_off, void* scratch, void* stream);

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
