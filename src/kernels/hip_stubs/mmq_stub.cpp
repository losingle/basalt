#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/ggml/ggml.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::prefill::mmq {

bool built() { return false; }
bool supported(int /*ggml_type*/) { return false; }
bool fits(int /*ggml_type*/, int64_t /*w_rows*/) { return false; }

size_t matrix_bytes(int ggml_type_id, int64_t rows, int64_t cols) {
    const int64_t qk = ggml_blck_size(static_cast<ggml_type>(ggml_type_id));
    if (qk <= 0) return 0;
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / qk) *
           ggml_type_size(static_cast<ggml_type>(ggml_type_id));
}

size_t read_past_bytes(int ggml_type_id, int64_t cols) {
    const int64_t qk = ggml_blck_size(static_cast<ggml_type>(ggml_type_id));
    if (qk <= 0) return 0;
    const int64_t per = 256 / qk;
    const int64_t blocks = cols / qk;
    return per > 1
        ? static_cast<size_t>((per - blocks % per) % per) * ggml_type_size(static_cast<ggml_type>(ggml_type_id))
        : 0;
}

size_t gu_slot_bytes(int gate_type, int up_type, int64_t n_ff, int64_t n_embd) {
    if (up_type == gate_type) return matrix_bytes(gate_type, 2 * n_ff, n_embd);
    const size_t a = ggml_type_size(static_cast<ggml_type>(gate_type));
    const size_t b = ggml_type_size(static_cast<ggml_type>(up_type));
    if (a == 0 || b == 0) return 0;
    size_t x = a, y = b;
    while (y != 0) {
        const size_t t = x % y;
        x = y;
        y = t;
    }
    size_t l = a / x * b;
    while (l % 16 != 0) l *= 2;
    const size_t raw = matrix_bytes(gate_type, n_ff, n_embd) + matrix_bytes(up_type, n_ff, n_embd);
    return (raw + l - 1) / l * l;
}

int64_t q8_blocks(int64_t cols) {
    return ((cols + 511) / 512) * 4;
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return static_cast<size_t>(rows) * static_cast<size_t>(q8_blocks(cols)) * 144;
}

void quantize(const float* /*x*/, const int32_t* /*ids*/, void* /*xq*/, int /*ggml_type*/, int64_t /*cols*/,
              int64_t /*ld*/, int64_t /*rows*/, void* /*stream*/) {
    throw std::runtime_error("mmq::quantize not ported in HIP Phase 1");
}

void gather_q8(const void* /*xq*/, int64_t /*src_rows*/, const int32_t* /*ids*/, void* /*dst*/, int64_t /*rows*/,
               int64_t /*cols*/, void* /*stream*/) {
    throw std::runtime_error("mmq::gather_q8 not ported in HIP Phase 1");
}

void load(int /*ggml_type*/, int64_t /*w_rows*/) {}

Context::Context() = default;
Context::~Context() = default;

void Context::run(const Product& /*p*/, void* /*stream*/) {
    (void)ctx_;
    throw std::runtime_error("mmq::Context::run not ported in HIP Phase 1 (use --spec 1)");
}

void gather_native(const void* /*gate*/, const void* /*up*/, size_t /*gate_bytes*/, const void* /*down*/,
                   size_t /*d_bytes*/, void* /*gu_dst*/, void* /*d_dst*/, void* /*stream*/, const void* /*tail*/,
                   void* /*tail_dst*/, size_t /*up_bytes*/) {
    throw std::runtime_error("mmq::gather_native not ported in HIP Phase 1");
}

bool gather_native_group(const GatherGroup& /*g*/, size_t /*up_off*/, size_t /*gate_bytes*/, size_t /*down_off*/,
                         size_t /*d_bytes*/, void* /*gu_dst*/, size_t /*gu_stride*/, void* /*d_dst*/,
                         size_t /*d_stride*/, void* /*stream*/, size_t /*tail_off*/, void* /*tail_dst*/,
                         size_t /*up_bytes*/) {
    return false;
}

void gather_q2(const uint8_t* /*blob*/, void* /*gu_dst*/, void* /*d_dst*/, void* /*stream*/) {
    throw std::runtime_error("mmq::gather_q2 not ported in HIP Phase 1");
}

void swiglu(const float* /*gu*/, float* /*h*/, int64_t /*rows*/, int64_t /*n_ff*/, bool /*interleaved*/,
            void* /*stream*/, const float* /*tail*/, const int32_t* /*bounds*/, int /*n*/,
            const SwigluForm& /*form*/) {
    throw std::runtime_error("mmq::swiglu not ported in HIP Phase 1");
}

void iota(int32_t* /*dst*/, int64_t /*n*/, void* /*stream*/) {
    throw std::runtime_error("mmq::iota not ported in HIP Phase 1");
}

}  // namespace basalt::prefill::mmq
