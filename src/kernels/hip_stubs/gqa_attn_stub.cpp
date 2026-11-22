#include "basalt/kernels/gqa_attn.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    constexpr int64_t kChunk = 32;
    constexpr int64_t kDecSplits = 64;
    const int64_t chunks = (max_cells + kChunk - 1) / kChunk + 1;
    const int64_t splits = std::min<int64_t>(kDecSplits, std::max<int64_t>(chunks, 1));
    return static_cast<size_t>(T) * static_cast<size_t>(n_head) * static_cast<size_t>(splits) *
           static_cast<size_t>(head_dim + 2);
}

void gqa_decode_attn(const float* /*q*/, const uint16_t* /*k_cache*/, const uint16_t* /*v_cache*/,
                     int /*n_head*/, int /*n_kv*/, int64_t /*pos0*/, int /*T*/, float* /*scratch*/,
                     int64_t /*max_cells*/, float* /*out*/, void* /*stream*/, const int32_t* /*pos_dev*/,
                     KvInt8 /*q8*/, const float* /*gate_q*/, uint16_t* /*gated16*/, KvFar /*far_kv*/) {
    throw std::runtime_error("gqa_decode_attn not ported in HIP Phase 1 (use inkling2_kernels)");
}

void gqa_decode_attn_segs(const float* /*q*/, int /*n_head*/, int /*n_kv*/, const GqaSeg* /*segs*/,
                          int /*n_seg*/, float* /*scratch*/, int64_t /*max_cells*/, float* /*out*/,
                          void* /*stream*/, const float* /*gate_q*/, uint16_t* /*gated16*/) {
    throw std::runtime_error("gqa_decode_attn_segs not ported in HIP Phase 1 (use inkling2_kernels)");
}

void gqa_window_attn(const float* /*q*/, const uint16_t* /*k_cache*/, const uint16_t* /*v_cache*/,
                     int /*n_head*/, int /*n_kv*/, int /*head_dim*/, int64_t /*pos0*/, int /*T*/,
                     int64_t /*hi*/, int64_t /*window*/, int64_t /*cap*/, float* /*scratch*/,
                     int64_t /*scratch_cells*/, float* /*out*/, void* /*stream*/, bool /*block*/) {
    throw std::runtime_error("gqa_window_attn not ported in HIP Phase 1");
}

void gqa_prompt_plan_device(int /*device*/) {}

size_t gqa_prompt_split_floats(int64_t T, int n_head, int splits) {
    return static_cast<size_t>(splits) * static_cast<size_t>(T) * static_cast<size_t>(n_head) * 258;
}

void gqa_prompt_attn_bf16(const uint16_t* /*q*/, int /*n_head*/, int /*n_kv*/, int64_t /*pos0*/,
                          int64_t T, uint16_t* /*out*/, void* /*stream*/, KvInt8 /*q8*/,
                          float* /*split_scratch*/, size_t /*split_floats*/, KvFar /*far_kv*/) {
    if (T <= 0) return;
    throw std::runtime_error("gqa_prompt_attn_bf16 not ported in HIP Phase 1");
}

void gqa_prompt_attn(const float* /*q*/, const uint16_t* /*k_cache*/, const uint16_t* /*v_cache*/,
                     int /*n_head*/, int /*n_kv*/, int64_t /*pos0*/, int64_t T, float* /*out*/,
                     void* /*stream*/, KvInt8 /*q8*/, float* /*split_scratch*/,
                     size_t /*split_floats*/, KvFar /*far_kv*/) {
    if (T <= 0) return;
    throw std::runtime_error("gqa_prompt_attn not ported in HIP Phase 1");
}

}  // namespace basalt::kernels
