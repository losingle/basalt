// src/models/inkling2/kernels/tp2_comm_test.cpp - Dual-GPU TP2 collective & head-fusion symmetry regression tests.
// Verifies tp2_should_fuse_final_head() invariance and exercises Tp2Comm decode collectives + head synchronization
// across devices 0 and 1 in lockstep against double-precision CPU references. Exit 77 if < 2 GPUs or !BASALT_HIP.
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/tp2_comm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::inkling2;

namespace {

constexpr int E = kWidth;
constexpr int kExperts = 128;
std::mt19937 rng(41);
int failures = 0;

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        const cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "tp2_comm_test CUDA/HIP error %s:%d: %s\n",           \
                         __FILE__, __LINE__, cudaGetErrorString(_e));                  \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct DevScope {
    std::vector<std::pair<int, void*>> allocs;
    ~DevScope() {
        for (auto it = allocs.rbegin(); it != allocs.rend(); ++it) {
            (void) cudaSetDevice(it->first);
            (void) cudaFree(it->second);
        }
    }
    template <class T> T* upload(int dev, const std::vector<T>& h) {
        CHECK_CUDA(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = h.size() * sizeof(T) + 16;
        CHECK_CUDA(cudaMalloc(&p, bytes));
        CHECK_CUDA(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        allocs.emplace_back(dev, p);
        return p;
    }
    template <class T> T* zeros(int dev, size_t n) {
        CHECK_CUDA(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = n * sizeof(T) + 16;
        CHECK_CUDA(cudaMalloc(&p, bytes));
        CHECK_CUDA(cudaMemset(p, 0, bytes));
        CHECK_CUDA(cudaDeviceSynchronize());
        allocs.emplace_back(dev, p);
        return p;
    }
};

template <class T> std::vector<T> download(int dev, const T* d, size_t n) {
    CHECK_CUDA(cudaSetDevice(dev));
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

double h2d(uint16_t h) {
    __half_raw r;
    r.x = h;
    return (double) __half2float(__half(r));
}

uint16_t f2h(float f) { return __half_raw(__float2half(f)).x; }

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs((double) got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = std::isfinite(max_abs) && max_ref > 1e-6 && rel <= tol;
    std::printf("%-48s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}

void check_cond(const char* what, bool ok) {
    std::printf("%-48s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

void check_q8(const char* what, int dev, const void* dq8, const std::vector<float>& x, int rows, int width) {
    const size_t nb = (size_t) rows * width / 32;
    const std::vector<uint8_t> q = download(dev, static_cast<const uint8_t*>(dq8), nb * 36);
    bool ok = true;
    for (size_t b = 0; b < nb && ok; ++b) {
        const float* v = &x[b * 32];
        float amax = 0.f, sum = 0.f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(v[i]));
            sum += v[i];
        }
        const float d = amax / 127.0f;
        uint16_t dh, sh;
        std::memcpy(&dh, &q[b * 36], 2);
        std::memcpy(&sh, &q[b * 36 + 2], 2);
        ok = dh == f2h(d) && std::fabs(h2d(sh) - (double) sum) <= 1e-3 * std::max(1.0, std::fabs((double) sum));
        for (int i = 0; i < 32 && ok; ++i) {
            const float t = amax == 0.f ? 0.f : std::max(-127.f, std::min(127.f, std::round(v[i] / d)));
            ok = (int8_t) q[b * 36 + 4 + i] == (int8_t) t;
        }
    }
    check_cond(what, ok);
}

#if defined(BASALT_HIP)

bool owns_expert(int32_t eid, int rank, const std::vector<uint32_t>* owner_mask) {
    if (!owner_mask) return (eid & 1) == rank;
    return (((*owner_mask)[eid >> 5] >> (eid & 31u)) & 1u) == (uint32_t) rank;
}

std::vector<uint32_t> make_asym_42_86_mask() {
    std::vector<uint32_t> mask(16, 0u);
    for (int e = 42; e < kExperts; ++e) {
        mask[e >> 5] |= (1u << (e & 31));
    }
    return mask;
}

std::vector<int32_t> make_test_ids(int rows, int k, bool asym) {
    std::vector<int32_t> ids((size_t) rows * k);
    for (int r = 0; r < rows; ++r) {
        if (asym) {
            // Include boundary experts 41 (odd, rank 0 under 42+86) and 42 (even, rank 1 under 42+86)
            // plus mixed experts across both partitions.
            ids[(size_t) r * k + 0] = 41;
            ids[(size_t) r * k + 1] = 42;
            for (int si = 2; si < k; ++si) {
                ids[(size_t) r * k + si] = (si < 4) ? ((r * 7 + si * 11) % 41) : (43 + ((r * 13 + si * 17) % 85));
            }
        } else {
            for (int si = 0; si < k; ++si) {
                const int base = (si & 1) ? 1 : 0;
                ids[(size_t) r * k + si] = base + 2 * ((r * 9 + si * 5) % 64);
            }
        }
    }
    return ids;
}

std::vector<double> mix_ref(const std::vector<const std::vector<float>*>& st, const float* q, int r) {
    const size_t n = st.size();
    std::vector<double> inv(n), sc(n);
    double m = -1e300;
    for (size_t i = 0; i < n; ++i) {
        double ss = 0.0, d = 0.0;
        for (int c = 0; c < E; ++c) {
            const double x = (*st[i])[(size_t) r * E + c];
            ss += x * x;
            d += (double) q[c] * x;
        }
        inv[i] = 1.0 / std::sqrt(ss / E + 1e-6);
        sc[i] = d * inv[i] / std::sqrt((double) E);
        m = std::max(m, sc[i]);
    }
    double den = 0.0;
    for (double& v : sc) den += (v = std::exp(v - m));
    std::vector<double> out(E, 0.0);
    for (int c = 0; c < E; ++c) {
        for (size_t i = 0; i < n; ++i) {
            out[c] += sc[i] / den * (*st[i])[(size_t) r * E + c] * inv[i];
        }
    }
    return out;
}

std::vector<double> norm_ref(const std::vector<double>& x, const std::vector<float>& w, double eps = 1e-6) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / (double) x.size() + eps);
    std::vector<double> y(x.size());
    for (size_t c = 0; c < x.size(); ++c) y[c] = x[c] * inv * w[c];
    return y;
}

double conv_input_vec(const std::vector<double>& x_sum, const std::vector<float>& ring, const std::vector<int32_t>& pos,
                      int r, int j, int c) {
    if (r - j >= 0) return x_sum[(size_t) (r - j) * E + c];
    const int p = pos[r] - j;
    if (p < 0) return 0.0;
    return (double) ring[(size_t) (p % kConvRing) * E + c];
}

void compute_moe_postconv_ref(const std::vector<float>& ex0, const std::vector<float>& ex1,
                              const std::vector<float>& rw, const std::vector<int32_t>& ids,
                              const std::vector<uint32_t>* owner_mask, int rows, int k,
                              const std::vector<int32_t>& pos, const std::vector<float>& taps,
                              const std::vector<float>& ring_init, const std::vector<float>& resid,
                              std::vector<double>& ref_sum, std::vector<double>& ref_out,
                              std::vector<double>& ref_ring) {
    ref_sum.assign((size_t) rows * E, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int si = 0; si < k; ++si) {
            const int32_t eid = ids[(size_t) r * k + si];
            const double w = rw[(size_t) r * k + si];
            const bool r0_owns = owns_expert(eid, 0, owner_mask);
            const auto& ex = r0_owns ? ex0 : ex1;
            const size_t base = ((size_t) r * k + si) * E;
            for (int c = 0; c < E; ++c) {
                ref_sum[(size_t) r * E + c] += w * (double) ex[base + c];
            }
        }
    }
    ref_out.resize((size_t) rows * E);
    const double inv_norm = 1.0 / std::sqrt((double) kConv + 1.0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < E; ++c) {
            double acc = 0.0;
            for (int j = 0; j < kConv; ++j) {
                acc += (double) taps[(size_t) c * kConv + (kConv - 1 - j)] *
                       conv_input_vec(ref_sum, ring_init, pos, r, j, c);
            }
            ref_out[(size_t) r * E + c] = (acc + ref_sum[(size_t) r * E + c]) * inv_norm + (double) resid[(size_t) r * E + c];
        }
    }
    ref_ring.assign(ring_init.begin(), ring_init.end());
    for (int r = 0; r < rows; ++r) {
        const int slot = pos[r] % kConvRing;
        for (int c = 0; c < E; ++c) {
            ref_ring[(size_t) slot * E + c] = ref_sum[(size_t) r * E + c];
        }
    }
}

void test_allreduce_moe_postconv(Tp2Comm& comm, cudaStream_t s0, cudaStream_t s1) {
    const int k = 8;
    const std::vector<uint32_t> asym_mask = make_asym_42_86_mask();
    for (int rows : {1, 2, 8}) {
        for (bool asym : {false, true}) {
            DevScope mem;
            const int p0 = (rows == 2) ? 1 : 40;
            std::vector<int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = p0 + r;

            const std::vector<int32_t> ids = make_test_ids(rows, k, asym);
            const std::vector<float> rw = randn((size_t) rows * k, 0.35f, 0.8f);
            const std::vector<float> ex_true0 = randn((size_t) rows * k * E, 0.4f);
            const std::vector<float> ex_true1 = randn((size_t) rows * k * E, 0.4f);
            // Poison unowned slots differently on each rank to verify ownership masking.
            std::vector<float> ex0 = ex_true0, ex1 = ex_true1;
            const std::vector<uint32_t>* mask_ptr = asym ? &asym_mask : nullptr;
            for (int r = 0; r < rows; ++r) {
                for (int si = 0; si < k; ++si) {
                    const size_t off = ((size_t) r * k + si) * E;
                    if (!owns_expert(ids[(size_t) r * k + si], 0, mask_ptr)) {
                        std::fill_n(ex0.begin() + off, E, 1234.0f);
                    }
                    if (!owns_expert(ids[(size_t) r * k + si], 1, mask_ptr)) {
                        std::fill_n(ex1.begin() + off, E, -1234.0f);
                    }
                }
            }
            const std::vector<float> taps = randn((size_t) E * kConv, 0.3f);
            const std::vector<float> ring_init = randn((size_t) kConvRing * E, 0.4f);
            const std::vector<float> resid = randn((size_t) rows * E, 0.8f);

            const float* d_ex0 = mem.upload(0, ex0);
            const float* d_ex1 = mem.upload(1, ex1);
            const float* d_rw0 = mem.upload(0, rw);
            const float* d_rw1 = mem.upload(1, rw);
            const int32_t* d_ids0 = mem.upload(0, ids);
            const int32_t* d_ids1 = mem.upload(1, ids);
            const int32_t* d_pos0 = mem.upload(0, pos);
            const int32_t* d_pos1 = mem.upload(1, pos);
            const float* d_taps0 = mem.upload(0, taps);
            const float* d_taps1 = mem.upload(1, taps);
            float* d_ring0 = mem.upload(0, ring_init);
            float* d_ring1 = mem.upload(1, ring_init);
            const float* d_resid0 = mem.upload(0, resid);
            const float* d_resid1 = mem.upload(1, resid);
            float* d_out0 = mem.zeros<float>(0, (size_t) rows * E);
            float* d_out1 = mem.zeros<float>(1, (size_t) rows * E);
            float* d_tap0 = mem.zeros<float>(0, (size_t) rows * E);
            float* d_tap1 = mem.zeros<float>(1, (size_t) rows * E);
            const uint32_t* d_mask0 = asym ? mem.upload(0, asym_mask) : nullptr;
            const uint32_t* d_mask1 = asym ? mem.upload(1, asym_mask) : nullptr;

            CHECK_CUDA(cudaSetDevice(0));
            comm.allreduce_moe_postconv_decode(0, d_ex0, d_rw0, d_ids0, rows, k, d_pos0, d_taps0, d_ring0,
                                               d_resid0, d_out0, d_tap0, s0, d_mask0);
            CHECK_CUDA(cudaSetDevice(1));
            comm.allreduce_moe_postconv_decode(1, d_ex1, d_rw1, d_ids1, rows, k, d_pos1, d_taps1, d_ring1,
                                               d_resid1, d_out1, d_tap1, s1, d_mask1);
            CHECK_CUDA(cudaSetDevice(0));
            CHECK_CUDA(cudaStreamSynchronize(s0));
            CHECK_CUDA(cudaSetDevice(1));
            CHECK_CUDA(cudaStreamSynchronize(s1));

            std::vector<double> ref_sum, ref_out, ref_ring;
            compute_moe_postconv_ref(ex_true0, ex_true1, rw, ids, mask_ptr, rows, k, pos, taps, ring_init, resid,
                                     ref_sum, ref_out, ref_ring);

            const double tol = (rows == 1) ? 2e-5 : 5e-3;
            char label[96];
            std::snprintf(label, sizeof label, "moe_postconv (rows=%d, %s) r0", rows, asym ? "42+86" : "sym");
            const std::vector<float> out0 = download(0, d_out0, (size_t) rows * E);
            const std::vector<float> out1 = download(1, d_out1, (size_t) rows * E);
            const std::vector<float> tap0 = download(0, d_tap0, (size_t) rows * E);
            const std::vector<float> tap1 = download(1, d_tap1, (size_t) rows * E);
            const std::vector<float> ring0 = download(0, d_ring0, (size_t) kConvRing * E);
            const std::vector<float> ring1 = download(1, d_ring1, (size_t) kConvRing * E);
            report(label, out0, ref_out, tol);
            std::snprintf(label, sizeof label, "moe_postconv (rows=%d, %s) r1", rows, asym ? "42+86" : "sym");
            report(label, out1, ref_out, tol);
            check_cond("  rank0 == rank1", out0 == out1);
            check_cond("  tap0 == out0 & tap1 == out1", tap0 == out0 && tap1 == out1);
            std::snprintf(label, sizeof label, "  ring (rows=%d, %s)", rows, asym ? "42+86" : "sym");
            report(label, ring0, ref_ring, tol);
            check_cond("  ring0 == ring1", ring0 == ring1);
        }
    }
}

void test_allreduce_moe_postconv_mix_norm(Tp2Comm& comm, cudaStream_t s0, cudaStream_t s1) {
    const int k = 8;
    const std::vector<uint32_t> asym_mask = make_asym_42_86_mask();
    for (int rows : {1, 3, 8}) {
        for (int n_out : {1, 3}) {
            const bool asym = (n_out == 3);
            DevScope mem;
            const int p0 = 50;
            std::vector<int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = p0 + r;

            const std::vector<int32_t> ids = make_test_ids(rows, k, asym);
            const std::vector<float> rw = randn((size_t) rows * k, 0.35f, 0.8f);
            const std::vector<float> ex_true0 = randn((size_t) rows * k * E, 0.4f);
            const std::vector<float> ex_true1 = randn((size_t) rows * k * E, 0.4f);
            std::vector<float> ex0 = ex_true0, ex1 = ex_true1;
            const std::vector<uint32_t>* mask_ptr = asym ? &asym_mask : nullptr;
            for (int r = 0; r < rows; ++r) {
                for (int si = 0; si < k; ++si) {
                    const size_t off = ((size_t) r * k + si) * E;
                    if (!owns_expert(ids[(size_t) r * k + si], 0, mask_ptr)) {
                        std::fill_n(ex0.begin() + off, E, 1234.0f);
                    }
                    if (!owns_expert(ids[(size_t) r * k + si], 1, mask_ptr)) {
                        std::fill_n(ex1.begin() + off, E, -1234.0f);
                    }
                }
            }
            const std::vector<float> taps = randn((size_t) E * kConv, 0.3f);
            const std::vector<float> ring_init = randn((size_t) kConvRing * E, 0.4f);
            const std::vector<float> resid = randn((size_t) rows * E, 0.8f);
            const std::vector<float> b0 = randn((size_t) rows * E, 0.6f);
            const std::vector<float> b1 = randn((size_t) rows * E, 0.9f);
            const std::vector<float> queries = randn((size_t) n_out * E, 0.05f);
            std::vector<std::vector<float>> nw(n_out);
            for (int q = 0; q < n_out; ++q) nw[q] = randn(E, 0.1f, 1.0f);

            const float* d_ex0 = mem.upload(0, ex0);
            const float* d_ex1 = mem.upload(1, ex1);
            const float* d_rw0 = mem.upload(0, rw);
            const float* d_rw1 = mem.upload(1, rw);
            const int32_t* d_ids0 = mem.upload(0, ids);
            const int32_t* d_ids1 = mem.upload(1, ids);
            const int32_t* d_pos0 = mem.upload(0, pos);
            const int32_t* d_pos1 = mem.upload(1, pos);
            const float* d_taps0 = mem.upload(0, taps);
            const float* d_taps1 = mem.upload(1, taps);
            float* d_ring0 = mem.upload(0, ring_init);
            float* d_ring1 = mem.upload(1, ring_init);
            const float* d_resid0 = mem.upload(0, resid);
            const float* d_resid1 = mem.upload(1, resid);
            float* d_out0 = mem.zeros<float>(0, (size_t) rows * E);
            float* d_out1 = mem.zeros<float>(1, (size_t) rows * E);
            float* d_tap0 = mem.zeros<float>(0, (size_t) rows * E);
            float* d_tap1 = mem.zeros<float>(1, (size_t) rows * E);
            const uint32_t* d_mask0 = asym ? mem.upload(0, asym_mask) : nullptr;
            const uint32_t* d_mask1 = asym ? mem.upload(1, asym_mask) : nullptr;

            MixNorm mn0, mn1;
            mn0.st.s[0] = mem.upload(0, b0);
            mn0.st.s[1] = mem.upload(0, b1);
            mn0.st.s[2] = d_out0;   // aliases out -> exercises in-register forwarding
            mn0.st.n = 3;
            mn0.queries = mem.upload(0, queries);
            mn0.eps = 1e-6f;

            mn1.st.s[0] = mem.upload(1, b0);
            mn1.st.s[1] = mem.upload(1, b1);
            mn1.st.s[2] = d_out1;
            mn1.st.n = 3;
            mn1.queries = mem.upload(1, queries);
            mn1.eps = 1e-6f;

            const size_t q8_bytes = (size_t) rows * (E / 32) * 36;
            for (int q = 0; q < n_out; ++q) {
                mn0.norm[q] = mem.upload(0, nw[q]);
                mn1.norm[q] = mem.upload(1, nw[q]);
                mn0.q8[q] = mem.zeros<uint8_t>(0, q8_bytes);
                mn1.q8[q] = mem.zeros<uint8_t>(1, q8_bytes);
                if (n_out == 1) {
                    mn0.norm_out = mem.zeros<float>(0, (size_t) rows * E);
                    mn1.norm_out = mem.zeros<float>(1, (size_t) rows * E);
                } else {
                    mn0.norm_out_arr[q] = mem.zeros<float>(0, (size_t) rows * E);
                    mn1.norm_out_arr[q] = mem.zeros<float>(1, (size_t) rows * E);
                }
            }

            CHECK_CUDA(cudaSetDevice(0));
            comm.allreduce_moe_postconv_mix_norm_decode(0, d_ex0, d_rw0, d_ids0, rows, k, d_pos0, d_taps0, d_ring0,
                                                        d_resid0, d_out0, d_tap0, mn0, n_out, s0, d_mask0);
            CHECK_CUDA(cudaSetDevice(1));
            comm.allreduce_moe_postconv_mix_norm_decode(1, d_ex1, d_rw1, d_ids1, rows, k, d_pos1, d_taps1, d_ring1,
                                                        d_resid1, d_out1, d_tap1, mn1, n_out, s1, d_mask1);
            CHECK_CUDA(cudaSetDevice(0));
            CHECK_CUDA(cudaStreamSynchronize(s0));
            CHECK_CUDA(cudaSetDevice(1));
            CHECK_CUDA(cudaStreamSynchronize(s1));

            std::vector<double> ref_sum, ref_out, ref_ring;
            compute_moe_postconv_ref(ex_true0, ex_true1, rw, ids, mask_ptr, rows, k, pos, taps, ring_init, resid,
                                     ref_sum, ref_out, ref_ring);

            const double tol_out = (rows == 1) ? 2e-5 : 5e-3;
            const double tol_mn = (rows == 1) ? 2e-5 : 8e-3;
            char label[96];
            const std::vector<float> out0 = download(0, d_out0, (size_t) rows * E);
            const std::vector<float> out1 = download(1, d_out1, (size_t) rows * E);
            const std::vector<float> tap0 = download(0, d_tap0, (size_t) rows * E);
            const std::vector<float> tap1 = download(1, d_tap1, (size_t) rows * E);
            std::snprintf(label, sizeof label, "moe_postconv_mn (rows=%d, n_out=%d) out", rows, n_out);
            report(label, out0, ref_out, tol_out);
            check_cond("  out0 == out1 & tap == out", out0 == out1 && tap0 == out0 && tap1 == out1);

            std::vector<float> ref_out_f32(ref_out.begin(), ref_out.end());
            std::vector<const std::vector<float>*> sp = {&b0, &b1, &ref_out_f32};
            for (int q = 0; q < n_out; ++q) {
                std::vector<double> ref_mn((size_t) rows * E);
                for (int r = 0; r < rows; ++r) {
                    const std::vector<double> y = norm_ref(mix_ref(sp, queries.data() + (size_t) q * E, r), nw[q]);
                    std::copy(y.begin(), y.end(), ref_mn.begin() + (size_t) r * E);
                }
                const float* p0 = (n_out == 1) ? mn0.norm_out : mn0.norm_out_arr[q];
                const float* p1 = (n_out == 1) ? mn1.norm_out : mn1.norm_out_arr[q];
                const std::vector<float> g0 = download(0, p0, (size_t) rows * E);
                const std::vector<float> g1 = download(1, p1, (size_t) rows * E);
                std::snprintf(label, sizeof label, "  norm_out[%d] (rows=%d, n_out=%d) r0", q, rows, n_out);
                report(label, g0, ref_mn, tol_mn);
                std::snprintf(label, sizeof label, "  norm_out[%d] (rows=%d, n_out=%d) r1", q, rows, n_out);
                report(label, g1, ref_mn, tol_mn);
                std::snprintf(label, sizeof label, "  q8[%d] (rows=%d, n_out=%d) r0", q, rows, n_out);
                check_q8(label, 0, mn0.q8[q], g0, rows, E);
                std::snprintf(label, sizeof label, "  q8[%d] (rows=%d, n_out=%d) r1", q, rows, n_out);
                check_q8(label, 1, mn1.q8[q], g1, rows, E);
            }
        }
    }
}

void test_allreduce_post_attn(Tp2Comm& comm, cudaStream_t s0, cudaStream_t s1) {
    for (int rows : {1, 8}) {
        for (bool boundary : {false, true}) {
            DevScope mem;
            const int p0 = 70, nb = 2;
            std::vector<int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = p0 + r;

            const std::vector<float> o0 = randn((size_t) rows * E, 0.4f);
            const std::vector<float> o1 = randn((size_t) rows * E, 0.4f);
            const std::vector<float> taps = randn((size_t) E * kConv, 0.3f);
            const std::vector<float> ring_init = randn((size_t) kConvRing * E, 0.4f);
            const std::vector<float> hid = randn((size_t) rows * E, 0.9f);
            const std::vector<float> q = randn(E, 0.05f);
            const std::vector<float> nw = randn(E, 0.1f, 1.0f);
            std::vector<std::vector<float>> blocks(nb);
            for (int i = 0; i < nb; ++i) blocks[i] = randn((size_t) rows * E, 0.6f + 0.3f * i);

            auto fill_pa = [&](int dev, const std::vector<float>& o) {
                PostAttn pa;
                pa.o = mem.upload(dev, o);
                pa.pos = mem.upload(dev, pos);
                pa.taps = mem.upload(dev, taps);
                pa.ring = mem.upload(dev, ring_init);
                pa.hid = mem.upload(dev, hid);
                pa.boundary = boundary;
                pa.resid = mem.zeros<float>(dev, (size_t) rows * E);
                for (int i = 0; i < nb; ++i) pa.blocks[pa.n_blocks++] = mem.upload(dev, blocks[i]);
                pa.query = mem.upload(dev, q);
                pa.norm = mem.upload(dev, nw);
                pa.eps = 1e-6f;
                pa.q8 = mem.zeros<uint8_t>(dev, (size_t) rows * (E / 32) * 36);
                pa.norm_out = mem.zeros<float>(dev, (size_t) rows * E);
                return pa;
            };

            PostAttn pa0 = fill_pa(0, o0);
            PostAttn pa1 = fill_pa(1, o1);

            CHECK_CUDA(cudaSetDevice(0));
            comm.allreduce_post_attn_mrow(0, pa0, rows, s0);
            CHECK_CUDA(cudaSetDevice(1));
            comm.allreduce_post_attn_mrow(1, pa1, rows, s1);
            CHECK_CUDA(cudaSetDevice(0));
            CHECK_CUDA(cudaStreamSynchronize(s0));
            CHECK_CUDA(cudaSetDevice(1));
            CHECK_CUDA(cudaStreamSynchronize(s1));

            std::vector<double> o_sum((size_t) rows * E);
            for (size_t i = 0; i < o_sum.size(); ++i) o_sum[i] = (double) o0[i] + (double) o1[i];
            std::vector<double> ref_res((size_t) rows * E);
            std::vector<float> ref_res_f32((size_t) rows * E);
            const double inv_norm = 1.0 / std::sqrt((double) kConv + 1.0);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < E; ++c) {
                    double acc = 0.0;
                    for (int j = 0; j < kConv; ++j) {
                        acc += (double) taps[(size_t) c * kConv + (kConv - 1 - j)] *
                               conv_input_vec(o_sum, ring_init, pos, r, j, c);
                    }
                    const double v = (acc + o_sum[(size_t) r * E + c]) * inv_norm +
                                     (boundary ? 0.0 : (double) hid[(size_t) r * E + c]);
                    ref_res[(size_t) r * E + c] = v;
                    ref_res_f32[(size_t) r * E + c] = (float) v;
                }
            }

            std::vector<const std::vector<float>*> sp;
            for (const auto& b : blocks) sp.push_back(&b);
            if (boundary) sp.push_back(&hid);
            sp.push_back(&ref_res_f32);
            std::vector<double> ref_norm((size_t) rows * E);
            for (int r = 0; r < rows; ++r) {
                const std::vector<double> y = norm_ref(mix_ref(sp, q.data(), r), nw);
                std::copy(y.begin(), y.end(), ref_norm.begin() + (size_t) r * E);
            }

            const double tol = (rows == 1) ? 2e-5 : 8e-3;
            char label[96];
            const std::vector<float> res0 = download(0, pa0.resid, (size_t) rows * E);
            const std::vector<float> res1 = download(1, pa1.resid, (size_t) rows * E);
            const std::vector<float> nrm0 = download(0, pa0.norm_out, (size_t) rows * E);
            const std::vector<float> nrm1 = download(1, pa1.norm_out, (size_t) rows * E);
            std::snprintf(label, sizeof label, "post_attn (rows=%d%s) resid r0", rows, boundary ? ", boundary" : "");
            report(label, res0, ref_res, tol);
            std::snprintf(label, sizeof label, "post_attn (rows=%d%s) resid r1", rows, boundary ? ", boundary" : "");
            report(label, res1, ref_res, tol);
            std::snprintf(label, sizeof label, "  norm_out (rows=%d%s) r0", rows, boundary ? ", boundary" : "");
            report(label, nrm0, ref_norm, tol);
            std::snprintf(label, sizeof label, "  norm_out (rows=%d%s) r1", rows, boundary ? ", boundary" : "");
            report(label, nrm1, ref_norm, tol);
            check_cond("  rank0 == rank1 (resid & norm_out)", res0 == res1 && nrm0 == nrm1);
            check_q8("  q8 r0", 0, pa0.q8, nrm0, rows, E);
            check_q8("  q8 r1", 1, pa1.q8, nrm1, rows, E);
        }
    }
}

void test_head_sync(Tp2Comm& comm, cudaStream_t s0, cudaStream_t s1) {
    DevScope mem;
    const int head_rows = 3, v0 = 1024, v1 = 1024, n_vocab = v0 + v1;
    const float softcap_val = 30.0f;

    const std::vector<float> l0 = randn((size_t) head_rows * v0, 18.0f);
    const std::vector<float> l1 = randn((size_t) head_rows * v1, 18.0f);
    const std::vector<float> direct1 = randn((size_t) head_rows * v1, 5.0f);

    const float* d_l0 = mem.upload(0, l0);
    const float* d_l1 = mem.upload(1, l1);
    const float* d_direct1 = mem.upload(1, direct1);
    float* d_gpu0_logits = mem.zeros<float>(0, (size_t) head_rows * n_vocab);

    // 1. head_store_rank0 + head_push_rank1 + head_wait_rank0
    CHECK_CUDA(cudaSetDevice(0));
    comm.head_store_rank0(d_l0, d_gpu0_logits, head_rows, v0, n_vocab, softcap_val, s0);
    CHECK_CUDA(cudaSetDevice(1));
    comm.head_push_rank1(d_l1, d_gpu0_logits, head_rows, v0, v1, n_vocab, softcap_val, s1);
    CHECK_CUDA(cudaSetDevice(0));
    comm.head_wait_rank0(s0);
    CHECK_CUDA(cudaStreamSynchronize(s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamSynchronize(s1));

    const std::vector<float> got_full = download(0, d_gpu0_logits, (size_t) head_rows * n_vocab);
    std::vector<double> ref_full((size_t) head_rows * n_vocab);
    for (int r = 0; r < head_rows; ++r) {
        for (int c = 0; c < v0; ++c) {
            const double x = (double) l0[(size_t) r * v0 + c];
            ref_full[(size_t) r * n_vocab + c] = softcap_val * std::tanh(x / softcap_val);
        }
        for (int c = 0; c < v1; ++c) {
            const double x = (double) l1[(size_t) r * v1 + c];
            ref_full[(size_t) r * n_vocab + v0 + c] = softcap_val * std::tanh(x / softcap_val);
        }
    }
    report("head_store_rank0 + head_push_rank1 + wait", got_full, ref_full, 2e-5);

    // 2. Direct P2P rank 1 write + head_signal_rank1 + head_wait_rank0
    CHECK_CUDA(cudaSetDevice(1));
    for (int r = 0; r < head_rows; ++r) {
        CHECK_CUDA(cudaMemcpyPeerAsync(d_gpu0_logits + (size_t) r * n_vocab + v0, 0,
                                       d_direct1 + (size_t) r * v1, 1,
                                       (size_t) v1 * sizeof(float), s1));
    }
    comm.head_signal_rank1(d_gpu0_logits, head_rows, v0, v1, n_vocab, s1);
    CHECK_CUDA(cudaSetDevice(0));
    comm.head_wait_rank0(s0);
    CHECK_CUDA(cudaStreamSynchronize(s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamSynchronize(s1));

    const std::vector<float> got_after = download(0, d_gpu0_logits, (size_t) head_rows * n_vocab);
    bool slice_ok = true;
    for (int r = 0; r < head_rows && slice_ok; ++r) {
        for (int c = 0; c < v1 && slice_ok; ++c) {
            slice_ok = got_after[(size_t) r * n_vocab + v0 + c] == direct1[(size_t) r * v1 + c];
        }
    }
    check_cond("head_signal_rank1 + head_wait_rank0", slice_ok);
}

#endif  // defined(BASALT_HIP)

}  // namespace

int main() {
    if (tp2_should_fuse_final_head(0) != false || tp2_should_fuse_final_head(1) != true) {
        std::fprintf(stderr, "tp2_should_fuse_final_head symmetry check FAILED\n");
        return 1;
    }
    std::printf("%-48s ok\n", "tp2_should_fuse_final_head(0)==false, (1)==true");

#if !defined(BASALT_HIP)
    std::printf("skip: BASALT_HIP is not enabled\n");
    return 77;
#else
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("skip: need >= 2 HIP GPUs (found %d)\n", n_dev);
        return 77;
    }

    Tp2Comm comm;
    std::string err;
    if (!comm.init(0, 1, kDecodeRows * kWidth, kWidth, err)) {
        std::fprintf(stderr, "Tp2Comm::init failed: %s\n", err.c_str());
        return 1;
    }

    cudaStream_t s0 = nullptr, s1 = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    test_allreduce_moe_postconv(comm, s0, s1);
    test_allreduce_moe_postconv_mix_norm(comm, s0, s1);
    test_allreduce_post_attn(comm, s0, s1);
    test_head_sync(comm, s0, s1);

    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamDestroy(s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamDestroy(s1));
    comm.close();

    std::printf("inkling2_tp2_comm_test: %d failures\n", failures);
    return failures ? 1 : 0;
#endif
}
