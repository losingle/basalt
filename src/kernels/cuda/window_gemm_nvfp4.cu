// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
#if defined(__HIP_PLATFORM_AMD__)
template <int RS, int NM, int NT, int ACT_MODE = 0, bool SPLIT_K = false, bool FUSE_NORM = false>
Kernel make_nvfp4_hip_kernel() {
    Kernel k;
    k.fn = wgemm_nvfp4_rs16_k4_hip_kernel<RS, NM, NT, ACT_MODE, SPLIT_K, FUSE_NORM>;
    k.threads = 128;
    k.smem = 0;
    k.rs = RS;
    k.ch = 64;
    k.nm = NM;
    return k;
}

const Kernel& nvfp4(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 0>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 0>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 0>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 2, 1, 0>(),
                        k2 = make_nvfp4_hip_kernel<16, 2, 2, 0>(),
                        k4 = make_nvfp4_hip_kernel<16, 2, 4, 0>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 1>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 1>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu_f16(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 2, 1, 1>(),
                        k2 = make_nvfp4_hip_kernel<16, 2, 2, 1>(),
                        k4 = make_nvfp4_hip_kernel<16, 2, 4, 1>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f32(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 2>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 2>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16_splitk(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1, true, false>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 1, true, false>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 1, true, false>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f32_splitk(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2, true, false>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 2, true, false>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 2, true, false>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16_splitk_norm(int nt) {
    (void) nt;
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1, true, true>();
    return k1;
}

const Kernel& nvfp4_f32_splitk_norm(int nt) {
    (void) nt;
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2, true, true>();
    return k1;
}
#else
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

const Kernel& nvfp4(int nt) {
    static const Kernel k1 = make_kernel<F, 64, 1, CH, ST, 1, MW>(), k2 = make_kernel<F, 64, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 64, 1, CH, ST, 4, MW>(), k8 = make_kernel<F, 64, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu(int nt) {
    static const Kernel k1 = make_kernel<F, 32, 2, CH, ST, 1, MW>(), k2 = make_kernel<F, 32, 2, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 32, 2, CH, ST, 4, MW>(), k8 = make_kernel<F, 32, 2, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}
#endif

}  // namespace basalt::kernels::wgemm::detail
