#include "basalt/kernels/window_gemm.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels::wgemm {

std::size_t act_bytes(int64_t K) {
    return static_cast<std::size_t>(kRows) * static_cast<std::size_t>(K) * sizeof(uint16_t);
}

void q8_planes(const void* /*src*/, int64_t /*rows*/, int64_t /*K*/, void* /*dst*/, void* /*stream*/) {
    throw std::runtime_error("wgemm::q8_planes not ported in HIP Phase 1 (use --spec 1)");
}

void pack(const float* /*src*/, int64_t /*rows*/, int64_t /*K*/, int T, void* /*dst*/, void* /*stream*/) {
    if (T > 0) {
        throw std::runtime_error("wgemm::pack not ported in HIP Phase 1 (use --spec 1)");
    }
}

void norm_pack(const float* /*x*/, const float* /*norm_w*/, float /*eps*/, int64_t /*K*/, int T,
               void* /*dst*/, float* /*x_norm_out*/, void* /*stream*/) {
    if (T > 0) {
        throw std::runtime_error("wgemm::norm_pack(f32) not ported in HIP Phase 1 (use --spec 1)");
    }
}

void norm_pack(const uint16_t* /*x*/, const float* /*norm_w*/, float /*eps*/, int64_t /*K*/, int T,
               void* /*dst*/, float* /*x_norm_out*/, void* /*stream*/) {
    if (T > 0) {
        throw std::runtime_error("wgemm::norm_pack(bf16) not ported in HIP Phase 1 (use --spec 1)");
    }
}

void plan_device(int /*dev*/) {}

void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets) {
    const std::size_t rows = (c.epi == Epilogue::SwiGLU)
        ? static_cast<std::size_t>(2 * c.m[0].rows)
        : [&] {
              std::size_t r = 0;
              for (int i = 0; i < c.n; ++i) r += static_cast<std::size_t>(c.m[i].rows);
              return r;
          }();
    partial_floats = 64 * static_cast<std::size_t>(kRows) * rows;
    tickets = rows;
}

void gemm(const Call& /*c*/, const void* /*a*/, int /*T*/, const Workspace& /*ws*/, void* /*stream*/) {
    throw std::runtime_error("wgemm::gemm not ported in HIP Phase 1 (use --spec 1)");
}

}  // namespace basalt::kernels::wgemm
