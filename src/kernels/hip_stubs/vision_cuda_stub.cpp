#include "basalt/vision/encoder_cuda.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::vision {

bool probe_device(std::string& err) {
    err = "vision_cuda not ported in HIP Phase 1";
    return false;
}

void* current_context() {
    return nullptr;
}

struct CudaEncoder::Impl {
    std::string err = "vision_cuda not ported in HIP Phase 1";
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() = default;

bool CudaEncoder::init(const Mmproj& /*mp*/, int /*max_tokens*/, std::string& err) {
    err = impl_->err;
    return false;
}

bool CudaEncoder::encode(const std::vector<float>& /*patches*/, Size /*canvas*/, std::vector<float>& /*out*/,
                         const TapFn& /*tap*/) {
    return false;
}

bool CudaEncoder::encode_padded(const Image& /*img*/, std::vector<float>& /*out*/, const TapFn& /*tap*/) {
    return false;
}

bool CudaEncoder::stage(const Mmproj& /*mp*/, bool /*pinned*/, std::string& err) {
    err = impl_->err;
    return false;
}

bool CudaEncoder::create(std::string& err) {
    err = impl_->err;
    return false;
}

size_t CudaEncoder::weights_bytes() const {
    return 0;
}

size_t CudaEncoder::arena_bytes(int /*max_tokens*/) const {
    return 0;
}

bool CudaEncoder::attach(void* /*arena*/, size_t /*bytes*/, int /*max_tokens*/, std::string& err) {
    err = impl_->err;
    return false;
}

void CudaEncoder::detach() {}

size_t CudaEncoder::device_bytes() const {
    return 0;
}

std::string CudaEncoder::last_error() const {
    return impl_->err;
}

}  // namespace basalt::vision
