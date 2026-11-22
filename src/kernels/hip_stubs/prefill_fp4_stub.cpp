#include "basalt/prefill/moe_fp4.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::prefill::fp4 {

namespace {
constexpr int kKTile = 128;
constexpr size_t kAStage = static_cast<size_t>(kTileTokens) * (kKTile / 2 + kKTile / 16);
}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (static_cast<size_t>((rows + kTileTokens - 1) / kTileTokens) + static_cast<size_t>(experts)) *
           static_cast<size_t>(cols / kKTile) * kAStage;
}

size_t scale_count(int64_t rows, int experts) {
    return (static_cast<size_t>((rows + kTileTokens - 1) / kTileTokens) + static_cast<size_t>(experts)) * kTileTokens;
}

void plan(const int32_t* /*bounds*/, int /*n*/, int32_t* /*tile_off*/, void* /*stream*/) {
    throw std::runtime_error("fp4::plan not ported in HIP Phase 1 (use --spec 1)");
}

void rebase(const int32_t* /*bounds*/, int /*n*/, int32_t* /*out*/, void* /*stream*/) {
    throw std::runtime_error("fp4::rebase not ported in HIP Phase 1 (use --spec 1)");
}

void quantize(const float* /*x*/, const int32_t* /*ids*/, const int32_t* /*bounds*/, const int32_t* /*tile_off*/,
              int /*n*/, void* /*a4*/, float* /*gs*/, int64_t /*cols*/, int64_t /*ld*/, int64_t rows,
              void* /*stream*/, bool /*two*/) {
    if (rows <= 0) return;
    throw std::runtime_error("fp4::quantize not ported in HIP Phase 1 (use --spec 1)");
}

void plan_blocks(const int32_t* /*bounds*/, int /*n*/, int32_t* /*tile_off*/, int32_t* /*blk_off*/,
                 void* /*stream*/) {
    throw std::runtime_error("fp4::plan_blocks not ported in HIP Phase 1 (use --spec 1)");
}

size_t token_bytes(int64_t tokens, int64_t cols) {
    return static_cast<size_t>(tokens) * static_cast<size_t>(cols / 2 + cols / 16);
}

void quantize_tokens(const float* /*x*/, int64_t tokens, int64_t /*cols*/, int64_t /*ld*/, void* /*a4*/,
                     float* /*gs*/, void* /*stream*/, bool /*two*/) {
    if (tokens <= 0) return;
    throw std::runtime_error("fp4::quantize_tokens not ported in HIP Phase 1 (use --spec 1)");
}

void run(const Product& /*p*/, void* /*stream*/) {
    throw std::runtime_error("fp4::run not ported in HIP Phase 1 (use --spec 1)");
}

void gather_tails(const Product& /*p*/, size_t /*tail_off*/, float* /*dst*/, void* /*stream*/) {
    throw std::runtime_error("fp4::gather_tails not ported in HIP Phase 1 (use --spec 1)");
}

void run_experts(const Group& /*g*/, int /*i0*/, int /*n*/, void* /*stream*/) {
    throw std::runtime_error("fp4::run_experts not ported in HIP Phase 1 (use --spec 1)");
}

int run_length(const Group& /*g*/, int /*i0*/, int64_t /*row_cap*/) {
    return 0;
}

int run_group(const Group& /*g*/, int64_t /*row_cap*/, void* /*stream*/) {
    return 0;
}

void cut_pieces(const int32_t* /*bounds*/, int /*n*/, int64_t /*cap*/, Pieces& out) {
    out.expert.clear();
    out.bounds.clear();
    out.group.clear();
}

}  // namespace basalt::prefill::fp4
