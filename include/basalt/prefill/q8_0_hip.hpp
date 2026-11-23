// include/basalt/prefill/q8_0_hip.hpp - Native RDNA4 (gfx1201) Magic-FP16 WMMA Q8_0 dense GEMM and fused MoE path.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::q8hip {

void f32_to_fp16(const float* src, uint16_t* dst, int64_t n_floats, void* stream);

/// y[M, N] = x_fp16[M, K] * w_q8_0[N, K]^T, where K > 0 and K % 64 == 0.
void gemm(const uint16_t* x_fp16, const uint8_t* w_q8_0, float* y, int64_t M, int64_t N, int64_t K, void* stream);

struct HipQ8Moe {
    const uint8_t* base = nullptr;
    size_t stride = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    int64_t n = 0;
    int64_t rows = 0;
    int64_t E = 0;
    int64_t F = 0;
    int64_t pairs = 0;
    const float* x = nullptr;          ///< [rows, E] FP32 input activations
    uint16_t* x_fp16 = nullptr;        ///< scratch: [rows, E] FP16 input activations
    uint16_t* h_fp16 = nullptr;        ///< scratch: [pairs, F] FP16 SwiGLU intermediate
    float* out = nullptr;              ///< output: [pairs, E] FP32 uncombined expert outputs
    const int32_t* bounds = nullptr;   ///< [n + 1] expert row bounds
    const int32_t* tok = nullptr;      ///< [pairs] token index (or null)
    const int32_t* dst = nullptr;      ///< [pairs] scatter destination row (or null)
    int32_t* blk_off = nullptr;        ///< scratch: [n + 1] 128-row block offsets
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
};

void run_moe(const HipQ8Moe& m, void* stream);

}  // namespace basalt::prefill::q8hip
