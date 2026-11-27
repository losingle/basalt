// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
#if defined(__HIP_PLATFORM_AMD__)
constexpr int RS = 64, CH = 128, ST = 1, MW = 1;   // single-stage fits 64 KiB LDS (BF16 = 16,384 B, Q8 = 8,704 B)
#else
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;
#endif
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: two where few wide blocks stream short slices
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int KB = 1, SST = 1;
#else
    constexpr int KB = 1, SST = KW == 8 && NT <= 2 ? 2 : 1;
#endif
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8(int kw, int nt) {
#if defined(__HIP_PLATFORM_AMD__)
    static const Kernel k[3][3] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 2 ? 2 : nt > 1 ? 1 : 0];
#else
    static const Kernel k[3][4] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>(), make_sliced<2, 8>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>(), make_sliced<4, 8>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>(), make_sliced<8, 8>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0];
#endif
}

template <Format F> const Kernel& dense_kernel(int nt) {
    constexpr int kFmt = (int) F;
#if defined(__HIP_PLATFORM_AMD__)
    static const Kernel k1 = make_kernel<kFmt, RS, 1, CH, ST, 1, MW>(),
                        k2 = make_kernel<kFmt, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<kFmt, RS, 1, CH, ST, 4, MW>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
#else
    static const Kernel k1 = make_kernel<kFmt, RS, 1, CH, ST, 1, MW>(),
                        k2 = make_kernel<kFmt, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<kFmt, RS, 1, CH, ST, 4, MW>(),
                        k8 = make_kernel<kFmt, RS, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
#endif
}

const Kernel& bf16(int nt) { return dense_kernel<Format::Bf16>(nt); }

const Kernel& q8(int nt) { return dense_kernel<Format::Q8>(nt); }

}  // namespace basalt::kernels::wgemm::detail
