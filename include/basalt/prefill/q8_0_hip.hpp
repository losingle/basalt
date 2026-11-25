// include/basalt/prefill/q8_0_hip.hpp - Native RDNA4 (gfx1201) Magic-FP16 WMMA Q8_0 dense GEMM and fused MoE path.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::q8hip {

void f32_to_fp16(const float* src, uint16_t* dst, int64_t n_floats, void* stream);

/// y[M, N] = x_fp16[M, K] * w_q8_0[N, K]^T, where K > 0 and K % 64 == 0.
void gemm(const uint16_t* x_fp16, const uint8_t* w_q8_0, float* y, int64_t M, int64_t N, int64_t K, void* stream);
/// Fused SWA Q/K/V projection over contiguous w_q8_0[nq + nk + nv, K], splitting columns into yq, yk, yv.
void gemm_qkv_split(const uint16_t* x_fp16, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                    int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream);
/// Fused full / pass2-3 Q/K/V projection over 3 independent FP16 inputs (x0, x1, x2) and contiguous w_q8_0[nq + nk + nv, K].
void gemm_qkv_seg(const uint16_t* x0, const uint16_t* x1, const uint16_t* x2, const uint8_t* w_q8_0,
                  float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                  void* stream);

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
    uint16_t* out_fp16 = nullptr;      ///< optional output: [pairs, E] FP16 uncombined expert outputs
    const int32_t* bounds = nullptr;   ///< [n + 1] expert row bounds
    const int32_t* tok = nullptr;      ///< [pairs] token index (or null)
    const int32_t* dst = nullptr;      ///< [pairs] scatter destination row (or null)
    int32_t* blk_off = nullptr;        ///< scratch: [n + 1] 128-row block offsets
    int64_t active_pairs_ub = 0;       ///< optional upper bound on active pairs for this rank
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    bool x_fp16_ready = false;
    bool x_fp8_ready = false;
    bool weights_fp8 = false;
};

void q8_0_experts_to_fp8(const uint8_t* src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
                         uint8_t* dst_base, size_t dst_stride, int64_t n_expert, int64_t E, int64_t F, void* stream);
void run_moe(const HipQ8Moe& m, void* stream);
void run_moe_fp8(const HipQ8Moe& m, void* stream);

void f32_to_q8_soa(const float* src, int8_t* dst_q, uint16_t* dst_d, int64_t rows, int64_t K, void* stream);
void gemm_q8(const int8_t* x_q, const uint16_t* x_d, const uint8_t* w_q8_0, float* y, int64_t M, int64_t N, int64_t K,
             void* stream);
void gemm_qkv_split_q8(const int8_t* x_q, const uint16_t* x_d, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                       int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream);
void gemm_qkv_seg_q8(const int8_t* xq0, const uint16_t* xd0, const int8_t* xq1, const uint16_t* xd1,
                     const int8_t* xq2, const uint16_t* xd2, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                     int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream);
void run_moe_i8(const HipQ8Moe& m, void* stream);

void q8_0_to_fp8_rows(const uint8_t* w_q8_0, uint8_t* w_fp8, float* w_scale, int64_t rows, int64_t K, void* stream);
void gemm_fp8(const uint8_t* x_fp8, const float* x_scale, const uint8_t* w_fp8, const float* w_scale, float* y,
              int64_t M, int64_t N, int64_t K, void* stream);
void gemm_qkv_split_fp8(const uint8_t* x_fp8, const float* x_scale, const uint8_t* w_fp8, const float* w_scale,
                        float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                        void* stream);
void gemm_qkv_seg_fp8(const uint8_t* x0, const float* xd0, const uint8_t* x1, const float* xd1,
                      const uint8_t* x2, const float* xd2, const uint8_t* w_fp8, const float* w_scale,
                      float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                      void* stream);

}  // namespace basalt::prefill::q8hip
