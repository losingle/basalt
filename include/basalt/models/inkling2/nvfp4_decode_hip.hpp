// include/basalt/models/inkling2/nvfp4_decode_hip.hpp - Zero-baggage gfx1201 in-place SoA NVFP4 repack and
// Inkling-2-Mini (E=2304, F=1152) decode MoE specialist kernels (GU + fused SwiGLU/q8_1 DN).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(BASALT_HIP)

namespace basalt::models::inkling2 {

// Fixed Inkling-2-Mini NVFP4 expert geometry (type 40: 36 B per 64 weights).
// Per matrix: contiguous 16B-aligned nibbles `qs` followed by contiguous sanitized UE4M3 scales `d`
// (`s & 0x7F`, with `0x7F -> 0`), with the 16-byte scale tail copied verbatim. Exact same byte footprint as AoS.
constexpr int kNvfp4Width = 2304;
constexpr int kNvfp4FF = 1152;
constexpr size_t kNvfp4MatrixBytes = 1492992;   ///< 1152 * 36 * 36 == 2304 * 18 * 36
constexpr size_t kNvfp4QsBytes = 1327104;       ///< 1152 * 1152 == 2304 * 576 (16B-aligned rows)
constexpr size_t kNvfp4ScaleBytes = 165888;     ///< 1152 * 144 == 2304 * 72 (sanitized UE4M3)
constexpr size_t kNvfp4UpOff = 1492992;
constexpr size_t kNvfp4DownOff = 2985984;
constexpr size_t kNvfp4TailOff = 4478976;       ///< 16-byte tail {s_gate, s_up, s_down, 0} (verbatim from AoS)
constexpr size_t kNvfp4BlobBytes = 4478992;

/// Repacks `n_expert` Inkling-2-Mini NVFP4 experts (`E=2304, F=1152`) at `experts_base + e * expert_stride`
/// in-place from AoS `block_nvfp4` into gfx1201-native SoA layout (16B-aligned `qs` + sanitized UE4M3 `d` with
/// `0x7F -> 0`, and verbatim 16-byte scale tail).
/// `tmp_buf` is a caller-owned transient device buffer of `tmp_bytes >= expert_stride` bytes (passing
/// `n_expert * expert_stride` repacks the entire layer in one pass; smaller buffers are chunked automatically).
void nvfp4_repack_layer_soa_hip(uint8_t* experts_base, size_t expert_stride, int n_expert,
                                uint8_t* tmp_buf, size_t tmp_bytes, void* stream);

/// Quantizes `n_expert` Q8_0 MoE experts (`E=2304, F=1152`) directly into gfx1201-native SoA NVFP4 format
/// (`kNvfp4BlobBytes = 4478992` bytes/expert: Gate + Up + Down + {s_gate, s_up, s_down, 0} tail).
/// Input expert `e` at `src_q8 + e * src_stride` has Gate at 0, Up at `src_up_off`, Down at `src_down_off`.
void q8_0_experts_to_nvfp4_soa_hip(const uint8_t* src_q8, size_t src_stride, size_t src_up_off, size_t src_down_off,
                                  uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert, void* stream);

/// Scratch bytes required by `nvfp4_soa_moe_decode_hip` for `cap_entries` expert-token pairs:
///   `gate[cap][1152]` fp32 + `up[cap][1152]` fp32 + `hq[cap][1152]` int8 + `hd[cap][36]` fp32 (all 256B-aligned).
inline size_t nvfp4_soa_moe_decode_scratch_bytes(int cap_entries) {
    const size_t n = static_cast<size_t>(cap_entries > 0 ? cap_entries : 1);
    const size_t fa = ((n * (size_t) kNvfp4FF * sizeof(float)) + 255u) & ~static_cast<size_t>(255u);
    const size_t hqa = ((n * (size_t) kNvfp4FF) + 255u) & ~static_cast<size_t>(255u);
    const size_t hda = ((n * (size_t) (kNvfp4FF / 32) * sizeof(float)) + 255u) & ~static_cast<size_t>(255u);
    return 2u * fa + hqa + hda;
}

/// Inkling-2-Mini SoA NVFP4 decode MoE forward (`E=2304, F=1152`, `k=8`, `T=1..16`):
///   Default (`BASALT_NVFP4_FUSE_SWIGLU=1`, `BASALT_NVFP4_DN_B256=1`):
///     1. `nvfp4_soa_gu_swiglu`: fused `Gate` + `Up` + softcapped SwiGLU + `q8_1` (`x_q8_1` staged in LDS -> `hq`/`hd`)
///     2. `nvfp4_soa_dn_b256`: 32 rows/CTA grouped `Down` reading `hq`/`hd` -> coalesced `float4` `out[pairs][2304]`
///   Fallback (`=0` toggles): 3-kernel `nvfp4_soa_gu` -> `swiglu_softcap_q8_1_soa` -> `nvfp4_soa_dn` (16 rows/CTA).
void nvfp4_soa_moe_decode_hip(const unsigned long long* grp_ptr, const int32_t* grp_start,
                              const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                              int cap_groups, int cap_entries, const void* x_q8_1, void* scratch,
                              float* out, float gate_softcap, float up_softcap, void* stream);

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
