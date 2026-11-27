// src/models/inkling2/model.cpp - loads an Inkling 2 pack: every weight to the main card, the embedding to mapped host
// memory, then the context sized from what the weights leave.
#include "basalt/core/gpu_mem_info.hpp"
#include "models/inkling2/model.hpp"

#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#if defined(BASALT_HIP)
#include "basalt/models/inkling2/nvfp4_decode_hip.hpp"
#include "basalt/models/inkling2/q8_soa_decode_hip.hpp"
#include "basalt/prefill/q8_0_hip.hpp"
#endif
#include "models/inkling2/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::inkling2 {
#if defined(BASALT_HIP)
void q8_0_experts_to_nvfp4_soa_hip(const uint8_t* src_q8, size_t src_stride, size_t src_up_off, size_t src_down_off,
                                  uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert, void* stream,
                                  int quant_mode);
void mxfp8_experts_to_nvfp4_soa_hip(const uint8_t* src_mxfp8, size_t src_stride, size_t src_up_off,
                                    size_t src_down_off, uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert,
                                    void* stream, int quant_mode);
#endif
namespace bk = basalt::kernels;
namespace {
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeMxfp8 = 46;
constexpr uint64_t kQ8Row = (uint64_t) kWidth / 32 * 34;   // bytes of a Q8_0 row of the hidden width
// what a session needs beside its caches (its row buffers, the expert scratch, the head's logits) and what the card keeps
// free for the kernels' modules and the driver
// Per-slot fixed device state (decode row buffers, expert scratch, logits, decode comm) excluding shared prompt/Session-0.
constexpr uint64_t kSlotFixedGpu0 = 192 * kMiB;
constexpr uint64_t kSlotFixedGpu1 = 128 * kMiB;
constexpr uint64_t kCardSpare = 1024 * kMiB;

uint64_t session_own_kv_bytes(const Geometry& g, bool fp8, int kv_heads) {
    int swa = 0;
    for (const Visit& v : g.visits) swa += g.swa[(size_t) v.layer] ? 1 : 0;
    const uint64_t elem = fp8 ? 1 : 2;
    const uint64_t per_pos = 2ull * (uint64_t) kv_heads * kHeadDim * elem;
    const uint64_t ring = (uint64_t) g.window + kDecodeRows;
    const uint64_t conv = (uint64_t) g.visits.size() * (uint64_t) kConvRing *
                          (2ull * (uint64_t) kv_heads * kHeadDim + 2ull * (uint64_t) g.n_embd) * 4ull;
    return (uint64_t) swa * per_pos * ring + conv;
}

uint64_t session_kv_bytes(const Geometry& g, int64_t context, bool fp8, int kv_heads) {
    int global = 0;
    for (const Visit& v : g.visits) global += !g.swa[(size_t) v.layer] ? 1 : 0;
    const uint64_t elem = fp8 ? 1 : 2;
    const uint64_t per_pos = 2ull * (uint64_t) kv_heads * kHeadDim * elem;
    return session_own_kv_bytes(g, fp8, kv_heads) + (uint64_t) global * per_pos * (uint64_t) context;
}

// The fused projection rows of a layer: tensor suffix, first row, rows, needed on a full layer only.
struct ProjPart {
    const char* suffix;
    int row0, rows;
    bool full_only;
};
constexpr ProjPart kProjParts[] = {
    {"attn_q.weight", kOffQ, 3072, false},       {"attn_rel.weight", kOffR, 384, false},
    {"attn_gate.weight", kOffGate, 3072, false}, {"attn_sink.weight", kOffSink, 24, false},
    {"attn_k.weight", kRowK, 1024, false},       {"attn_k_conv_proj.weight", kRowK + kOffTaps, 32, true},
    {"attn_v.weight", kRowV, 1024, false},       {"attn_v_conv_proj.weight", kRowV + kOffTaps, 32, true},
};
const char* const kStreamNames[kStreams] = {"q", "k", "v", "ffn"};
// A blob's stride on the card: whole blocks of its type and 16 bytes, so a kernel can read each expert's blocks in place.
uint64_t expert_stride(int type, uint64_t blob) {
    const uint64_t block = type == kTypeQ8_0 ? 34 : type == kTypeNvfp4 ? 36 : type == kTypeMxfp8 ? 132 : 1;
    uint64_t a = block, b = 16;
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    const uint64_t unit = block / a * 16;
    return (blob + unit - 1) / unit * unit;
}
}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, bool fp8, int kv_heads) {
    return session_kv_bytes(g, context, fp8, kv_heads) + kSlotFixedGpu0;
}

uint64_t pool_bytes(const Geometry& g, int64_t positions, bool fp8, bool int8, uint64_t gran, int kv_heads) {
    (void) int8;
    const uint64_t elem = fp8 ? 1 : 2;
    const uint64_t cells = (uint64_t) kv_heads * kHeadDim * elem * (uint64_t) positions;
    const uint64_t g_bytes = std::max<uint64_t>(gran, 1);
    uint64_t n = 0;
    for (const Visit& v : g.visits)
        if (!g.swa[(size_t) v.layer]) n += 2 * ((cells + g_bytes - 1) / g_bytes * g_bytes);
    return n;
}

uint64_t session_slot_bytes(const Geometry& g, const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                            int gpu, bool include_full_kv) {
#if defined(BASALT_HIP)
    const int kvh = tp2 ? (kKvHeads / 2) : kKvHeads;
    const uint64_t fixed = (tp2 && gpu != 0) ? kSlotFixedGpu1 : kSlotFixedGpu0;
#else
    (void) tp2;
    const int kvh = kKvHeads;
    const uint64_t fixed = kSlotFixedGpu0;
#endif
    const uint64_t kv = include_full_kv ? session_kv_bytes(g, context, fp8, kvh) : session_own_kv_bytes(g, fp8, kvh);
    uint64_t draft = 0;
    if (has_dspark) {
        if (gpu == 0) draft += dspark_session_bytes(pack);
        if (include_full_kv && (gpu == 0 || tp2))
            draft += dspark_pool_bytes(pack, context, 1, false, gpu, tp2, fp8);
    }
    return kv + fixed + draft;
}

uint64_t session_shared_bytes(const Geometry& g, const Pack& pack, bool fp8, bool tp2, bool has_dspark, int gpu) {
    (void) fp8;
#if defined(BASALT_HIP)
    const int kvh = tp2 ? (kKvHeads / 2) : kKvHeads;
    const uint64_t comm_prefill = tp2 ? (384ull * kMiB) : 0ull;
    const uint64_t slack = (gpu == 0) ? (128ull * kMiB) : (64ull * kMiB);
#else
    (void) tp2;
    const int kvh = kKvHeads;
    const uint64_t comm_prefill = 0ull;
    const uint64_t slack = (gpu == 0) ? (128ull * kMiB) : 0ull;
#endif
    const uint64_t prompt = (tp2 || gpu == 0) ? prompt_bytes(g, kvh) : 0ull;
    const uint64_t draft_shared =
        (gpu == 0 && has_dspark) ? (pack.dflash2.present ? 320ull * kMiB : 384ull * kMiB) : 0ull;
    return prompt + comm_prefill + draft_shared + slack;
}

uint64_t session_total_bytes(const Geometry& g, const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                             size_t n_sessions, int gpu) {
    const uint64_t slots = (uint64_t) std::max<size_t>(n_sessions, 1);
    return session_shared_bytes(g, pack, fp8, tp2, has_dspark, gpu) +
           slots * session_slot_bytes(g, pack, context, fp8, tp2, has_dspark, gpu);
}

uint64_t post_attach_reserve_bytes(const Pack& pack, int64_t context, bool fp8, bool tp2, bool has_dspark,
                                   size_t n_sessions, int gpu) {
    const uint64_t slots = (uint64_t) std::max<size_t>(n_sessions, 1);
    if (slots <= 1) return 0ull;
    // DFlash 2 uses tiny P2P sync flags in attach_peer(); only legacy DSpark allocates peer KV on GPU 1 per slot.
    const bool legacy_dspark_peer = has_dspark && !pack.dflash2.present;
    const uint64_t dspark_peer_kv =
        legacy_dspark_peer
            ? ((uint64_t) (context + 64) * (uint64_t) (kKvHeads / 2) * kHeadDim * (fp8 ? 1ull : 2ull) * 2ull)
            : 0ull;
    if (gpu == 0) return 64ull * kMiB + slots * 16ull * kMiB;
    return tp2 ? (64ull * kMiB + slots * (dspark_peer_kv + 16ull * kMiB)) : 0ull;
}

uint64_t pp2_kv_headroom_bytes(const Geometry& g, int64_t context, bool fp8, bool tp2) {
    if (!tp2) return 0ull;
    int global = 0, swa = 0;
    for (const Visit& v : g.visits) (g.swa[(size_t) v.layer] ? swa : global) += 1;
    const int half_global = (global + 1) / 2;
    const int half_swa = (swa + 1) / 2;
    const uint64_t elem = fp8 ? 1 : 2;
    const uint64_t half_kvh = kKvHeads / 2;
    const uint64_t per_pos = 2ull * half_kvh * kHeadDim * elem;  // K + V
    const uint64_t ring_cap = (uint64_t) g.window + kDecodeRows;
    const uint64_t conv_rings = (uint64_t) ((g.visits.size() + 1) / 2) * 2ull * (uint64_t) kConvRing *
                                half_kvh * kHeadDim * sizeof(float);
    return (uint64_t) half_global * per_pos * (uint64_t) context +
           (uint64_t) half_swa * per_pos * ring_cap + conv_rings;
}

InklingModel::InklingModel() = default;

InklingModel::~InklingModel() {
#if defined(BASALT_HIP)
    auto free_on = [](int dev, void*& ptr) {
        if (!ptr || dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        if (cudaSetDevice(dev) == cudaSuccess) cudaFree(ptr);
        cudaSetDevice(prev);
        ptr = nullptr;
    };
    free_on(device_, head_q8_soa_);
    free_on(peer_device_, head_peer_q8_soa_);
    free_on(device_, head_q8_p_);
    free_on(peer_device_, head_peer_q8_p_);
    free_on(device_, head_2bit_);
    free_on(peer_device_, head_peer_2bit_);
    for (uint8_t* p : full_out_tmp_)
        if (p) cudaFree(p);
    if (peer_device_ >= 0 && !peer_dev_.empty()) {
        int prev = 0;
        cudaGetDevice(&prev);
        if (cudaSetDevice(peer_device_) == cudaSuccess) {
            for (void* p : peer_dev_) cudaFree(p);
        }
        cudaSetDevice(prev);
    }
#endif
    for (void* p : dev_) cudaFree(p);
    for (void* p : copy_)
        if (p) cudaFree(p);
    for (const Range& r : ranges_) {
        if (r.handle) core::vmm::unmap(r.va, r.own, r.handle);
        core::vmm::unmap_only(r.va + r.own, r.bytes - r.own);
        core::vmm::release_range(r.va, r.bytes);
    }
    for (unsigned long long h : staging_) core::vmm::release(h);
    if (spill_host_) cudaFreeHost(spill_host_);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

float* InklingModel::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                           float* dst, int target_dev, uint64_t slice_off, uint64_t slice_floats) {
    const int dev = target_dev >= 0 ? target_dev : device_;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of the expected size" : " is missing");
        return nullptr;
    }
    const uint64_t take = slice_floats > 0 ? slice_floats : floats;
    const uint64_t copy_bytes = take * 4;
    void* p = dst;
    if (!p) {
        if (dev != device_) cudaSetDevice(dev);
        const cudaError_t e = cudaMalloc(&p, copy_bytes);
        if (dev != device_) cudaSetDevice(device_);
        if (e != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        if (dev == device_) dev_.push_back(p);
#if defined(BASALT_HIP)
        else peer_dev_.push_back(p);
#endif
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset + slice_off * 4;
    it.bytes = copy_bytes;
    it.dev = p;
    it.device = dev;
    reads.add(it);
    return static_cast<float*>(p);
}

uint16_t* InklingModel::small_bf16(const std::string& name, uint64_t values, core::LoadPlan& reads, int file, std::string& err,
                                   uint16_t* dst, int target_dev) {
    const int dev = target_dev >= 0 ? target_dev : device_;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != values * 2) {
        err = name + (t ? " is not BF16 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = dst;
    if (!p) {
        if (dev != device_) cudaSetDevice(dev);
        const cudaError_t e = cudaMalloc(&p, t->bytes);
        if (dev != device_) cudaSetDevice(device_);
        if (e != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        if (dev == device_) dev_.push_back(p);
#if defined(BASALT_HIP)
        else peer_dev_.push_back(p);
#endif
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = dev;
    reads.add(it);
    return static_cast<uint16_t*>(p);
}

model::Result InklingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                 std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "inkling2: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "inkling2: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "inkling2";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "inkling2: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
#if defined(BASALT_HIP)
    auto peer_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaSetDevice(peer_device_) != cudaSuccess) {
            cudaSetDevice(device_);
            return nullptr;
        }
        const cudaError_t e = cudaMalloc(&p, bytes);
        cudaSetDevice(device_);
        if (e != cudaSuccess) return nullptr;
        peer_dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    if (req.gpus.mode == program::GpuMode::Split || req.gpus.mode == program::GpuMode::Peer) {
        return {model::Status::Refused,
                "inkling2: HIP backend supports single-card or --gpu-mode tensor (split/peer modes are CUDA-only)"};
    }
    const std::vector<int> req_peers = req.gpus.peers();
    if (req.gpus.mode == program::GpuMode::Tensor && !req_peers.empty() && req_peers[0] != device_ &&
        req.expert_cache <= 0 && (g.n_expert % 2) == 0 && (kHeads % 2) == 0 && (kKvHeads % 2) == 0 &&
        (g.n_embd % 64) == 0 && (g.n_ff_exp % 64) == 0) {
        const int pdev = req_peers[0];
        int c01 = 0, c10 = 0;
        if (cudaDeviceCanAccessPeer(&c01, device_, pdev) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&c10, pdev, device_) == cudaSuccess && c01 && c10) {
            const auto en = [](int a, int b) {
                if (cudaSetDevice(a) != cudaSuccess) return false;
                const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
                return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
            };
            const bool ok0 = en(device_, pdev);
            const bool ok1 = en(pdev, device_);
            cudaSetDevice(device_);
            if (ok0 && ok1) {
                tp2_ = true;
                peer_device_ = pdev;
                const int64_t base_v0 = pack_.dflash2.present ? 70000ll : 88000ll;
                int64_t target_v0 = ((int64_t) g.n_vocab > base_v0 + 32ll) ? base_v0 : ((int64_t) g.n_vocab / 2);
                if (const char* env = std::getenv("BASALT_TP2_HEAD_V0")) {
                    char* end = nullptr;
                    const long long val = std::strtoll(env, &end, 10);
                    if (end != env && val > 0 && val < (long long) g.n_vocab) target_v0 = (int64_t) val;
                }
                head_v0_ = target_v0 & ~31ll;
                if (head_v0_ <= 0 || head_v0_ >= (int64_t) g.n_vocab) head_v0_ = ((int64_t) g.n_vocab / 2) & ~31ll;
                head_v1_ = (int64_t) g.n_vocab - head_v0_;
                if (head_v0_ <= 0 || head_v1_ <= 0) {
                    tp2_ = false;
                    peer_device_ = -1;
                    head_v0_ = head_v1_ = 0;
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    const uint64_t n_embd = (uint64_t) g.n_embd, n_vocab = (uint64_t) g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != n_vocab * n_embd * 2) return fail("token_embd.weight is not BF16 [n_embd][n_vocab]");
        if (cudaHostAlloc((void**) &embd_host_, t->bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return fail("cannot pin the token embedding's host memory");
        if (cudaHostGetDevicePointer((void**) &embd_dev_, embd_host_, 0) != cudaSuccess) return fail("cannot map the token embedding");
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(peer_device_);
            const cudaError_t e = cudaHostGetDevicePointer((void**) &embd_dev_peer_, embd_host_, 0);
            cudaSetDevice(device_);
            if (e != cudaSuccess) return fail("cannot map the token embedding on peer device");
        }
#endif
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.host = reinterpret_cast<uint8_t*>(embd_host_);
        reads.add(it);
    }
    // the head: the pack's BF16 rows rounded to Q8_0 as they load (full on main card for DSpark; upper half copied to peer in attach())
    {
        const TensorRef* t = pack_.find("output.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != n_vocab * n_embd * 2) return fail("output.weight is not BF16 [n_embd][n_vocab]");
        if (!(head_ = device_buf(n_vocab * kQ8Row))) return fail("out of device memory loading the head");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = head_;
        it.device = device_;
        it.conv = core::Conv::Bf16ToQ8_0;
        reads.add(it);
#if defined(BASALT_HIP)
        if (tp2_ && !(head_peer_ = peer_buf((uint64_t) head_v1_ * kQ8Row)))
            return fail("out of device memory allocating peer head shard");
#endif
    }
    if (!(embed_norm_ = small("token_embd_norm.weight", n_embd, reads, file, err)) ||
        !(output_norm_ = small("output_norm.weight", n_embd, reads, file, err)) ||
        !(output_query_ = small("output_res_query.weight", n_embd, reads, file, err)))
        return fail(err);
#if defined(BASALT_HIP)
    if (tp2_) {
        if (!(embed_norm_peer_ = small("token_embd_norm.weight", n_embd, reads, file, err, nullptr, peer_device_)) ||
            !(output_norm_peer_ = small("output_norm.weight", n_embd, reads, file, err, nullptr, peer_device_)) ||
            !(output_query_peer_ = small("output_res_query.weight", n_embd, reads, file, err, nullptr, peer_device_)))
            return fail(err);
    }
#endif

    uint64_t dense = n_vocab * kQ8Row, experts = 0;
    layers_.assign((size_t) g.n_layers, LayerWeights{});
#if defined(BASALT_HIP)
    if (tp2_) {
        peer_layers_.assign((size_t) g.n_layers, LayerWeights{});
        full_out_tmp_.assign((size_t) g.n_layers, nullptr);
    }
#endif
    // the loop's message queries of every core layer in one array: a pass's messages are one launch
    const uint64_t msg_floats = (uint64_t) kStreams * n_embd;
    if (!(msg_queries_ = reinterpret_cast<float*>(device_buf((uint64_t) (g.loop_end - g.loop_start) * msg_floats * 4))))
        return fail("out of device memory loading the loop's message queries");
#if defined(BASALT_HIP)
    if (tp2_ && !(msg_queries_peer_ = reinterpret_cast<float*>(peer_buf((uint64_t) (g.loop_end - g.loop_start) * msg_floats * 4))))
        return fail("out of device memory loading the peer loop's message queries");
#endif
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const bool full = !g.swa[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
#if defined(BASALT_HIP)
        if (tp2_) {
            LayerWeights& wp = peer_layers_[(size_t) l];
            constexpr int kProjH = kProj / 2;
            if (!(w.proj = device_buf((uint64_t) kProjH * kQ8Row)) || !(wp.proj = peer_buf((uint64_t) kProjH * kQ8Row)))
                return fail("out of device memory loading layer " + std::to_string(l));
            cudaMemset(w.proj, 0, (size_t) kProjH * kQ8Row);
            cudaSetDevice(peer_device_);
            cudaMemset(wp.proj, 0, (size_t) kProjH * kQ8Row);
            cudaSetDevice(device_);
            for (const ProjPart& part : kProjParts) {
                if (part.full_only && !full) continue;
                const TensorRef* t = pack_.find(b + part.suffix);
                if (!t || t->type != kTypeQ8_0 || t->bytes != (uint64_t) part.rows * kQ8Row)
                    return fail(b + part.suffix + (t ? " is not Q8_0 of the expected rows" : " is missing"));
                const uint64_t half_rows = (uint64_t) (part.rows / 2);
                const uint64_t half_row0 = (uint64_t) (part.row0 / 2);
                const uint64_t half_bytes = half_rows * kQ8Row;
                core::LoadItem it0;
                it0.file = file;
                it0.off = t->offset;
                it0.bytes = half_bytes;
                it0.dev = w.proj + half_row0 * kQ8Row;
                it0.device = device_;
                reads.add(it0);
                core::LoadItem it1;
                it1.file = file;
                it1.off = t->offset + half_bytes;
                it1.bytes = half_bytes;
                it1.dev = wp.proj + half_row0 * kQ8Row;
                it1.device = peer_device_;
                reads.add(it1);
            }
            {
                const TensorRef* t = pack_.find(b + "attn_output.weight");
                const uint64_t want = n_embd * (3072 / 32 * 34);
                const uint64_t half_want = n_embd * (1536 / 32 * 34);
                if (!t || t->type != kTypeQ8_0 || t->bytes != want)
                    return fail(b + "attn_output.weight is not Q8_0 [3072][n_embd]");
                void* full_tmp = nullptr;
                if (cudaMalloc(&full_tmp, want) != cudaSuccess)
                    return fail("out of device memory staging attn_output layer " + std::to_string(l));
                full_out_tmp_[(size_t) l] = static_cast<uint8_t*>(full_tmp);
                if (!(w.out = device_buf(half_want)) || !(wp.out = peer_buf(half_want)))
                    return fail("out of device memory loading layer " + std::to_string(l));
                core::LoadItem it;
                it.file = file;
                it.off = t->offset;
                it.bytes = t->bytes;
                it.dev = full_tmp;
                it.device = device_;
                reads.add(it);
                dense += (uint64_t) kProjH * kQ8Row + half_want;
            }
            auto S0 = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
            auto S1 = [&](const char* suffix, uint64_t floats) {
                return small(b + suffix, floats, reads, file, err, nullptr, peer_device_);
            };
            auto S0_half = [&](const char* suffix, uint64_t floats) {
                return small(b + suffix, floats, reads, file, err, nullptr, device_, 0, floats / 2);
            };
            auto S1_half = [&](const char* suffix, uint64_t floats) {
                return small(b + suffix, floats, reads, file, err, nullptr, peer_device_, floats / 2, floats / 2);
            };
            if (full) {
                if (!(w.q_norm = S0("attn_q_inp_norm.weight", n_embd)) ||
                    !(w.k_norm = S0("attn_k_inp_norm.weight", n_embd)) ||
                    !(w.v_norm = S0("attn_v_inp_norm.weight", n_embd)) ||
                    !(wp.q_norm = S1("attn_q_inp_norm.weight", n_embd)) ||
                    !(wp.k_norm = S1("attn_k_inp_norm.weight", n_embd)) ||
                    !(wp.v_norm = S1("attn_v_inp_norm.weight", n_embd)))
                    return fail(err);
            } else if (!(w.attn_norm = S0("attn_norm.weight", n_embd)) ||
                       !(wp.attn_norm = S1("attn_norm.weight", n_embd))) {
                return fail(err);
            }
            if (!(w.q_clip = S0_half("attn_q_clip.weight", kHeads * kHeadDim)) ||
                !(wp.q_clip = S1_half("attn_q_clip.weight", kHeads * kHeadDim)) ||
                !(w.r_clip = S0_half("attn_rel_clip.weight", kHeads * kRel)) ||
                !(wp.r_clip = S1_half("attn_rel_clip.weight", kHeads * kRel)) ||
                !(w.rel_table = S0("attn_rel_bias.weight", kRel * kExtent)) ||
                !(wp.rel_table = S1("attn_rel_bias.weight", kRel * kExtent)) ||
                !(w.k_conv = S0_half("attn_k_conv.weight", 1024 * kConv)) ||
                !(wp.k_conv = S1_half("attn_k_conv.weight", 1024 * kConv)) ||
                !(w.v_conv = S0_half("attn_v_conv.weight", 1024 * kConv)) ||
                !(wp.v_conv = S1_half("attn_v_conv.weight", 1024 * kConv)) ||
                !(w.attn_post_conv = S0("attn_post_conv.weight", n_embd * kConv)) ||
                !(wp.attn_post_conv = S1("attn_post_conv.weight", n_embd * kConv)) ||
                !(w.ffn_post_conv = S0("ffn_post_conv.weight", n_embd * kConv)) ||
                !(wp.ffn_post_conv = S1("ffn_post_conv.weight", n_embd * kConv)) ||
                !(w.ffn_query = S0("ffn_res_query.weight", n_embd)) ||
                !(wp.ffn_query = S1("ffn_res_query.weight", n_embd)) ||
                !(w.ffn_norm = S0("ffn_norm.weight", n_embd)) ||
                !(wp.ffn_norm = S1("ffn_norm.weight", n_embd)) ||
                !(w.router = S0("ffn_gate_inp.weight", (uint64_t) g.n_expert * n_embd)) ||
                !(wp.router = S1("ffn_gate_inp.weight", (uint64_t) g.n_expert * n_embd)) ||
                !(w.router_bias = S0("exp_probs_b.bias", (uint64_t) g.n_expert)) ||
                !(wp.router_bias = S1("exp_probs_b.bias", (uint64_t) g.n_expert)))
                return fail(err);
            if (l > 0 && (!(w.attn_query = S0("attn_res_query.weight", (full ? 3 : 1) * n_embd)) ||
                          !(wp.attn_query = S1("attn_res_query.weight", (full ? 3 : 1) * n_embd))))
                return fail(err);
            if (g.looped(l)) {
                if (!(w.msg_query = small(b + "loop_msg_query.weight", msg_floats, reads, file, err,
                                          msg_queries_ + (uint64_t) (l - g.loop_start) * msg_floats)) ||
                    !(wp.msg_query = small(b + "loop_msg_query.weight", msg_floats, reads, file, err,
                                           msg_queries_peer_ + (uint64_t) (l - g.loop_start) * msg_floats, peer_device_)))
                    return fail(err);
                const uint64_t rank = (uint64_t) g.gate_rank;
                for (int s = 0; s < kStreams; ++s) {
                    const std::string c = b + "loop_" + kStreamNames[s] + "_ctrl_";
                    if (!(w.ctrl_down[s] = small_bf16(c + "down.weight", rank * 2 * n_embd, reads, file, err)) ||
                        !(wp.ctrl_down[s] = small_bf16(c + "down.weight", rank * 2 * n_embd, reads, file, err, nullptr, peer_device_)))
                        return fail(err);
                    uint16_t* gf = reinterpret_cast<uint16_t*>(device_buf(2 * n_embd * rank * 2));
                    uint16_t* gfp = reinterpret_cast<uint16_t*>(peer_buf(2 * n_embd * rank * 2));
                    if (!gf || !gfp) return fail("out of device memory loading layer " + std::to_string(l));
                    if (!small_bf16(c + "gain.weight", n_embd * rank, reads, file, err, gf) ||
                        !small_bf16(c + "forget.weight", n_embd * rank, reads, file, err, gf + n_embd * rank) ||
                        !small_bf16(c + "gain.weight", n_embd * rank, reads, file, err, gfp, peer_device_) ||
                        !small_bf16(c + "forget.weight", n_embd * rank, reads, file, err, gfp + n_embd * rank, peer_device_))
                        return fail(err);
                    w.ctrl_gf[s] = gf;
                    wp.ctrl_gf[s] = gfp;
                }
            }
            const ExpertLayer& el = pack_.experts[(size_t) l];
            w.gu_type = wp.gu_type = el.gu_type;
            w.d_type = wp.d_type = el.d_type;
            w.blob_bytes = wp.blob_bytes = el.blob_bytes;
            w.expert_stride = wp.expert_stride = expert_stride(el.gu_type, el.blob_bytes);
            continue;
        }
#endif
        // the fused projection
        if (!(w.proj = device_buf((uint64_t) kProj * kQ8Row))) return fail("out of device memory loading layer " + std::to_string(l));
        cudaMemset(w.proj, 0, (size_t) kProj * kQ8Row);
        for (const ProjPart& part : kProjParts) {
            if (part.full_only && !full) continue;
            const TensorRef* t = pack_.find(b + part.suffix);
            if (!t || t->type != kTypeQ8_0 || t->bytes != (uint64_t) part.rows * kQ8Row)
                return fail(b + part.suffix + (t ? " is not Q8_0 of the expected rows" : " is missing"));
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.dev = w.proj + (uint64_t) part.row0 * kQ8Row;
            it.device = device_;
            reads.add(it);
        }
        {
            const TensorRef* t = pack_.find(b + "attn_output.weight");
            const uint64_t want = n_embd * (3072 / 32 * 34);
            if (!t || t->type != kTypeQ8_0 || t->bytes != want) return fail(b + "attn_output.weight is not Q8_0 [3072][n_embd]");
            if (!(w.out = device_buf(want))) return fail("out of device memory loading layer " + std::to_string(l));
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.dev = w.out;
            it.device = device_;
            reads.add(it);
        }
        dense += (uint64_t) kProj * kQ8Row + n_embd * (3072 / 32 * 34);
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
        if (full) {
            if (!(w.q_norm = S("attn_q_inp_norm.weight", n_embd)) || !(w.k_norm = S("attn_k_inp_norm.weight", n_embd)) ||
                !(w.v_norm = S("attn_v_inp_norm.weight", n_embd)))
                return fail(err);
        } else if (!(w.attn_norm = S("attn_norm.weight", n_embd))) {
            return fail(err);
        }
        if (!(w.q_clip = S("attn_q_clip.weight", kHeads * kHeadDim)) || !(w.r_clip = S("attn_rel_clip.weight", kHeads * kRel)) ||
            !(w.rel_table = S("attn_rel_bias.weight", kRel * kExtent)) || !(w.k_conv = S("attn_k_conv.weight", 1024 * kConv)) ||
            !(w.v_conv = S("attn_v_conv.weight", 1024 * kConv)) || !(w.attn_post_conv = S("attn_post_conv.weight", n_embd * kConv)) ||
            !(w.ffn_post_conv = S("ffn_post_conv.weight", n_embd * kConv)) || !(w.ffn_query = S("ffn_res_query.weight", n_embd)) ||
            !(w.ffn_norm = S("ffn_norm.weight", n_embd)) ||
            !(w.router = S("ffn_gate_inp.weight", (uint64_t) g.n_expert * n_embd)) ||
            !(w.router_bias = S("exp_probs_b.bias", (uint64_t) g.n_expert)))
            return fail(err);
        if (l > 0 && !(w.attn_query = S("attn_res_query.weight", (full ? 3 : 1) * n_embd))) return fail(err);
        if (g.looped(l)) {
            if (!(w.msg_query = small(b + "loop_msg_query.weight", msg_floats, reads, file, err,
                                      msg_queries_ + (uint64_t) (l - g.loop_start) * msg_floats)))
                return fail(err);
            const uint64_t rank = (uint64_t) g.gate_rank;
            for (int s = 0; s < kStreams; ++s) {
                const std::string c = b + "loop_" + kStreamNames[s] + "_ctrl_";
                if (!(w.ctrl_down[s] = small_bf16(c + "down.weight", rank * 2 * n_embd, reads, file, err))) return fail(err);
                uint16_t* gf = reinterpret_cast<uint16_t*>(device_buf(2 * n_embd * rank * 2));
                if (!gf) return fail("out of device memory loading layer " + std::to_string(l));
                if (!small_bf16(c + "gain.weight", n_embd * rank, reads, file, err, gf) ||
                    !small_bf16(c + "forget.weight", n_embd * rank, reads, file, err, gf + n_embd * rank))
                    return fail(err);
                w.ctrl_gf[s] = gf;
            }
        }
        // the experts' layout; they load once the context has said how many stay on the card
        const ExpertLayer& el = pack_.experts[(size_t) l];
        w.gu_type = el.gu_type;
        w.d_type = el.d_type;
        w.blob_bytes = el.blob_bytes;
        w.expert_stride = expert_stride(el.gu_type, el.blob_bytes);
    }
    fp8_ = req.kv == "fp8";
    int8_ = req.kv == "int8";
    // DSPARK HOOK: the drafter's weights (none with --spec 1), before the context is sized from what the weights leave
    if (req.spec >= 2)
        if (model::Result r = dspark_plan(pack_, reads, file, device_, dspark_); !r.ok()) return r;

    // [vision] the image encoder staged before the context is sized, the room of its largest region kept free
    uint64_t vision_room = 0;
    if (req.vision) {
        if (!vis_.stage(pack_.vision, g.n_embd, err)) return fail("vision: " + err);
        vision_room = vis_.region_bytes();
        basalt::log::info("basalt inkling2", "image encoder: %.2f GiB staged in page-locked RAM, %.2f GiB of the card kept for it",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_room / (double) kGiB);
    }
#if defined(BASALT_HIP)
    vision_room_ = vision_room;
#endif

    // the context: every session reaches the whole --max-context, its full visits' cells backed from the card's KV pool as
    // its conversation grows; the pool is what the weights, the sessions' own buffers and the card's spare leave, at least
    // one session at the whole context or every session at its first granule, whichever is more
    {
        const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
        if (want < 1024 || (g.context_length > 0 && want > g.context_length))
            return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
        if (!core::vmm::supported()) return fail("the KV pool needs virtual memory management, which this card does not offer");
        const uint64_t gran = core::vmm::granularity();
        const uint64_t spare0 = kCardSpare + vision_room;   // [vision]
        const uint64_t spare1 = kCardSpare;
        const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
        const int kvh_card =
#if defined(BASALT_HIP)
            tp2_ ? (kKvHeads / 2) : kKvHeads;
#else
            kKvHeads;
#endif
        const bool is_tp2 =
#if defined(BASALT_HIP)
            tp2_;
#else
            false;
#endif
        const uint64_t pp_headroom = is_tp2 ? pp2_kv_headroom_bytes(g, want, fp8_, is_tp2) : 0ull;
        const auto own_slot_at = [&](int gpu) {
            return session_slot_bytes(g, pack_, want, fp8_, is_tp2, dspark_ != nullptr, gpu, false);
        };
        const auto shared_at = [&](int gpu) {
            return session_shared_bytes(g, pack_, fp8_, is_tp2, dspark_ != nullptr, gpu);
        };
        const auto one_on = [&](int c, int64_t positions, uint64_t round) {
            const uint64_t draft =
                (dspark_ && (c == 0 || !pack_.dflash2.present))
                    ? dspark_pool_bytes(pack_, positions, round, int8_, c, is_tp2, fp8_)
                    : 0ull;
            return pool_bytes(g, positions, fp8_, int8_, round, kvh_card) + draft;
        };
        const auto pool_on = [&](int c) {
            return req.kv_pool ? (n_sess * one_on(c, 1, gran)) : (n_sess * one_on(c, want, gran));
        };
        const auto plan_pool_on = [&](int c) {
            return (n_sess == 1) ? one_on(c, want, gran) : pool_on(c);
        };
        const auto kept_on = [&](int c) {
            return shared_at(c) + n_sess * own_slot_at(c) + (c == 0 ? spare0 : spare1) + pp_headroom;
        };
        // the experts: all on the card when they fit beside the asked context; else the least routed go to RAM, just enough
        // (spill.hpp). --expert-cache N keeps at most N on the card (a diagnostic).
        {
            size_t free0 = 0, total0 = 0;
            cudaMemGetInfo(&free0, &total0);
#if defined(BASALT_HIP)
            size_t free1 = 0, total1 = 0;
            if (tp2_) {
                cudaSetDevice(peer_device_);
                cudaMemGetInfo(&free1, &total1);
                cudaSetDevice(device_);
            }
#endif
            std::vector<uint64_t> stride;
            for (const LayerWeights& w : layers_) stride.push_back(w.expert_stride);
            uint64_t full = 0, per_exp = 0;
            for (uint64_t st : stride) {
                full += st * (uint64_t) g.n_expert;
                per_exp += st;
            }
#if defined(BASALT_HIP)
            const uint64_t non_exp0 = kept_on(0) + plan_pool_on(0);
            const uint64_t non_exp1 = kept_on(1) + plan_pool_on(1);
            if (tp2_) {
                bool allow_rep = true;
                if (const char* env = std::getenv("BASALT_TP2_REP_EXPERTS")) allow_rep = !(env[0] == '0' && env[1] == '\0');
                tp2_rep_experts_ = allow_rep && g.n_expert <= 512 &&
                                   (full + non_exp0 + (2ull << 30) <= free0) &&
                                   (full + non_exp1 + (2ull << 30) <= free1);
                if (tp2_rep_experts_) {
                    tp2_n0_experts_ = g.n_expert;
                    tp2_n1_experts_ = g.n_expert;
                } else {
                    const uint64_t avail_exp0 = free0 > non_exp0 ? (free0 - non_exp0) : 0;
                    const uint64_t avail_exp1 = free1 > non_exp1 ? (free1 - non_exp1) : 0;
                    const int n_half = g.n_expert / 2;
                    int forced_n0 = -1;
                    if (const char* env = std::getenv("BASALT_TP2_N0_EXPERTS")) {
                        char* end = nullptr;
                        const long val = std::strtol(env, &end, 10);
                        if (end != env && val > 0 && val < g.n_expert) forced_n0 = (int) val;
                    }
                    if (forced_n0 > 0) {
                        tp2_n0_experts_ = forced_n0;
                        tp2_n1_experts_ = g.n_expert - forced_n0;
                    } else if (avail_exp0 >= (uint64_t) n_half * per_exp &&
                               avail_exp1 >= (uint64_t) n_half * per_exp) {
                        tp2_n0_experts_ = n_half;
                        tp2_n1_experts_ = n_half;
                    } else {
                        const int max_n0 = (int) std::min<uint64_t>(g.n_expert - 1, per_exp ? avail_exp0 / per_exp : 0);
                        const int min_n0 =
                            (int) std::max<int64_t>(1, (int64_t) g.n_expert - (int64_t) (per_exp ? avail_exp1 / per_exp : 0));
                        if (avail_exp0 + avail_exp1 < full || min_n0 > max_n0) {
                            return fail("dual-GPU TP2+EP2 requires all experts to fit in VRAM across both GPUs "
                                        "(need " + std::to_string(full / kMiB) + " MiB experts; gpu0 avail " +
                                        std::to_string(avail_exp0 / kMiB) + " MiB, gpu1 avail " +
                                        std::to_string(avail_exp1 / kMiB) + " MiB)");
                        }
                        const int64_t ideal_n0 =
                            per_exp > 0 ? ((int64_t) n_half + ((int64_t) avail_exp0 - (int64_t) avail_exp1) / (int64_t) (2 * per_exp))
                                        : n_half;
                        tp2_n0_experts_ = (int) std::clamp<int64_t>(ideal_n0, min_n0, max_n0);
                        tp2_n1_experts_ = g.n_expert - tp2_n0_experts_;
                    }
                    if ((uint64_t) tp2_n0_experts_ * per_exp > avail_exp0 ||
                        (uint64_t) tp2_n1_experts_ * per_exp > avail_exp1) {
                        return fail("dual-GPU TP2+EP2 requires all experts to fit in VRAM on both GPUs "
                                    "(gpu0 needs " + std::to_string(((uint64_t) tp2_n0_experts_ * per_exp) / kMiB) +
                                    " MiB, avail " + std::to_string(avail_exp0 / kMiB) + " MiB; gpu1 needs " +
                                    std::to_string(((uint64_t) tp2_n1_experts_ * per_exp) / kMiB) + " MiB, avail " +
                                    std::to_string(avail_exp1 / kMiB) + " MiB)");
                    }
                }
            }
            const uint64_t short_b = (!tp2_ && (full + non_exp0 > free0))
                                         ? (full + non_exp0 - free0 + 128 * kMiB)
                                         : 0;
#else
            const uint64_t want_b = full + kept_on(0) + pool_on(0);
            // when some must go: a margin for the tables and maps allocated after the plan and the driver's own rounding
            const uint64_t short_b = want_b > free0 ? want_b - free0 + 128 * kMiB : 0;
#endif
            const int64_t keep = req.expert_cache > 0 ? req.expert_cache : -1;
            if (short_b > 0 || keep >= 0) {
#if defined(BASALT_HIP)
                if (tp2_) return fail("dual-GPU TP2+EP2 requires all experts to fit in VRAM on both GPUs");
#endif
                if (!core::vmm::supported()) return fail("the experts do not fit beside the context and this card has no virtual memory management");
                std::vector<std::pair<int32_t, int32_t>> rank;
                if (!req.expert_profile.empty()) {
                    uint64_t pb = 0;
                    int64_t slots = 0;
                    if (!platform::file_size(req.expert_profile, pb) ||
                        !core::read_expert_profile(core::FileRange{req.expert_profile, 0, pb}, g.n_layers, g.n_expert, rank, slots, err))
                        return fail("expert profile " + req.expert_profile + ": " + err);
                }
                if (!plan_spill(g.n_layers, g.n_expert, stride, core::vmm::granularity(), rank, short_b, keep, spill_, err))
                    return fail(err + " (--max-context " + std::to_string(want) + ")");
                // the RAM experts, the most routed first (the profile's order; without one, layer by layer)
                for (const auto& [l, e] : rank)
                    if (!spill_.slot[(size_t) l].empty() && spill_.slot[(size_t) l][(size_t) e] >= g.n_expert - spill_.n_spill[(size_t) l])
                        spill_order_.emplace_back(l, e);
                if (rank.empty())
                    for (int l = 0; l < g.n_layers; ++l)
                        for (int e = 0; e < g.n_expert; ++e)
                            if (!on_card(l, e)) spill_order_.emplace_back(l, e);
                elastic_ = keep < 0 && want > core::kElasticKvBase;
                uint64_t ram = 0;
                for (int l = 0; l < g.n_layers; ++l) ram += (uint64_t) spill_.n_spill[(size_t) l] * stride[(size_t) l];
                basalt::log::info("basalt inkling2",
                                  "experts: %lld of %lld in RAM (%.2f GiB, the least routed%s), %.2f GiB on the card with %.0f MiB of "
                                  "prompt staging, so --max-context %lld fits",
                                  (long long) spill_.spilled, (long long) g.n_layers * g.n_expert, (double) ram / (double) kGiB,
                                  rank.empty() ? ", no profile" : " by the profile", (double) spill_.device / (double) kGiB,
                                  (double) spill_.staging / (double) kMiB, (long long) want);
            }
            if (model::Result r = load_experts(reads, file, experts); !r.ok()) return r;
        }
        for (int c = 0; c < cards(); ++c) {
            const int dev = card_device(c);
            if (dev != device_) cudaSetDevice(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            if (dev != device_) cudaSetDevice(device_);
            const uint64_t kept = kept_on(c);
            const uint64_t least = plan_pool_on(c);
            if ((uint64_t) fb < kept + least) {
                const uint64_t per = one_on(c, 2, 1) - one_on(c, 1, 1);
                const uint64_t room = (uint64_t) fb > kept ? (uint64_t) fb - kept : 0ull;
                return fail("--max-context " + std::to_string(want) + " with " + std::to_string(n_sess) + " slot" +
                            (n_sess == 1 ? "" : "s") + " needs a KV pool of " + std::to_string(least >> 20) +
                            " MiB on device " + std::to_string(dev) + "; " + std::to_string(room >> 20) +
                            " MiB are left (about " + std::to_string(per ? room / per : 0) + " positions" +
                            (fp8_ || int8_ ? ")" : "; --kv fp8 halves a position's bytes)"));
            }
            kv_pool_[c].set_budget((uint64_t) fb - kept);
        }
        ctx_ = want;
        for (int c = 0; c < cards(); ++c) {
            if (!req.kv_pool) {
                basalt::log::info("basalt inkling2", "KV%s: each of the %llu slot%s holds its own %lld positions (--kv-pool off)",
                                  cards() > 1 ? (" on device " + std::to_string(card_device(c))).c_str() : "",
                                  (unsigned long long) n_sess, n_sess == 1 ? "" : "s", (long long) want);
            } else {
                const auto reach = [&](uint64_t slots) {
                    const uint64_t rest = (n_sess - slots) * one_on(c, 1, gran);
                    int64_t lo = 0, hi = want;
                    while (lo < hi) {
                        const int64_t mid = lo + (hi - lo + 1) / 2;
                        if (rest + slots * one_on(c, mid, gran) <= kv_pool_[c].budget()) lo = mid;
                        else hi = mid - 1;
                    }
                    return (long long) lo;
                };
                const long long each = reach(n_sess);
                basalt::log::info("basalt inkling2",
                                  "KV pool%s: %.0f MiB, %lld positions across the %llu slot%s (%lld a slot when all are full; one slot "
                                  "can reach %lld)",
                                  cards() > 1 ? (" on device " + std::to_string(card_device(c))).c_str() : "",
                                  (double) kv_pool_[c].budget() / (double) kMiB, each * (long long) n_sess,
                                  (unsigned long long) n_sess, n_sess == 1 ? "" : "s", each, reach(1));
            }
        }
    }
    basalt::log::info("basalt inkling2", "weights on the GPU: dense %.2f GiB, experts %.2f GiB; the embedding in host memory (%.2f GiB)",
                      (double) dense / (double) kGiB, (double) experts / (double) kGiB,
                      (double) (n_vocab * n_embd * 2) / (double) kGiB);
#if defined(BASALT_HIP)
    if (tp2_) {
        const std::string exp_desc = tp2_rep_experts_
                                         ? (std::to_string(g.n_expert) + "/card")
                                         : (tp2_asym_experts()
                                                ? (std::to_string(tp2_n0_experts_) + "+" + std::to_string(tp2_n1_experts_) + "/card")
                                                : (std::to_string(tp2_n0_experts_) + "/card"));
        basalt::log::info("basalt inkling2",
                          "dual-GPU TP2+EP2 (%s) enabled on devices %d and %d (kv_heads=%d/card, experts=%s, head_vocab=%lld+%lld)",
                          tp2_rep_experts_ ? "replicated-balanced" : "sharded",
                          device_, peer_device_, kKvHeads / 2, exp_desc.c_str(),
                          (long long) head_v0_, (long long) head_v1_);
    }
#endif
    model::Result r;
    for (int i = 0; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "inkling2: " + err};
        else sessions.push_back(std::move(s));
    }
    return r;
}

model::Result InklingModel::load_experts(core::LoadPlan& reads, int file, uint64_t& experts) {
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t gran = spill_.any() ? core::vmm::granularity() : 0;
    if (spill_.any()) {
        copy_.assign((size_t) g.n_layers * g.n_expert, nullptr);
        layer_copies_.assign((size_t) g.n_layers, 0);
        host_addr_.assign((size_t) g.n_layers * g.n_expert, 0);
    }
    // the RAM copies, every spilled layer's in slot order, and the staging their ranges share
    std::vector<uint64_t> host_at((size_t) g.n_layers, 0);
    if (spill_.any()) {
        uint64_t host = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            host_at[(size_t) l] = host;
            host += (uint64_t) spill_.n_spill[(size_t) l] * layers_[(size_t) l].expert_stride;
        }
        if (cudaHostAlloc((void**) &spill_host_, host, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return fail("cannot pin " + std::to_string(host >> 20) + " MiB of RAM for the experts that leave the card");
        std::memset(spill_host_, 0, host);
        for (uint64_t at = 0; at < spill_.staging; at += gran) {
            const unsigned long long h = core::vmm::create(gran);
            if (!h) return fail("out of device memory for the experts' prompt staging");
            staging_.push_back(h);
        }
    }
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const uint64_t eb = (uint64_t) g.n_expert * w.expert_stride;
        std::vector<unsigned long long> table((size_t) g.n_expert);
        const std::vector<int32_t>& slot = spill_.slot.empty() ? std::vector<int32_t>() : spill_.slot[(size_t) l];
        if (slot.empty()) {
            // the prompt path reads the last expert's down rows (n_ff 1152 columns) on to a multiple of 256 values: zeros there
            const uint64_t past = std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd),
                                           prefill::mmq::read_past_bytes(el.d_type, g.n_ff_exp));
#if defined(BASALT_HIP)
            if (tp2_) {
                LayerWeights& wp = peer_layers_[(size_t) l];
                auto peer_buf = [&](uint64_t bytes) -> uint8_t* {
                    void* p = nullptr;
                    if (cudaSetDevice(peer_device_) != cudaSuccess) {
                        cudaSetDevice(device_);
                        return nullptr;
                    }
                    const cudaError_t e = cudaMalloc(&p, bytes);
                    cudaSetDevice(device_);
                    if (e != cudaSuccess) return nullptr;
                    peer_dev_.push_back(p);
                    return static_cast<uint8_t*>(p);
                };
                if (tp2_rep_experts_) {
                    if (!(w.experts = device_buf(eb + past)) || !(wp.experts = peer_buf(eb + past)))
                        return fail("out of device memory loading layer " + std::to_string(l) + "'s replicated TP2 experts");
                    if (w.expert_stride != el.blob_bytes) {
                        cudaMemset(w.experts, 0, eb + past);
                        cudaSetDevice(peer_device_);
                        cudaMemset(wp.experts, 0, eb + past);
                        cudaSetDevice(device_);
                        for (int e = 0; e < g.n_expert; ++e) {
                            core::LoadItem it;
                            it.file = file;
                            it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                            it.bytes = el.blob_bytes;
                            it.dev = w.experts + (uint64_t) e * w.expert_stride;
                            it.device = device_;
                            reads.add(it);
                        }
                    } else {
                        if (past) {
                            cudaMemset(w.experts + eb, 0, past);
                            cudaSetDevice(peer_device_);
                            cudaMemset(wp.experts + eb, 0, past);
                            cudaSetDevice(device_);
                        }
                        core::LoadItem it;
                        it.file = file;
                        it.off = pack_.experts_range.offset + el.offset;
                        it.bytes = eb;
                        it.dev = w.experts;
                        it.device = device_;
                        reads.add(it);
                    }
                    experts += eb;
                    std::vector<unsigned long long> table1((size_t) g.n_expert, 0ull);
                    for (int e = 0; e < g.n_expert; ++e) {
                        table[(size_t) e] = (unsigned long long) (w.experts + (uint64_t) e * w.expert_stride);
                        table1[(size_t) e] = (unsigned long long) (wp.experts + (uint64_t) e * w.expert_stride);
                    }
                    if (!(w.blob_table = reinterpret_cast<unsigned long long*>(device_buf(table.size() * 8))) ||
                        cudaMemcpy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
                        return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
                    if (!(wp.blob_table = reinterpret_cast<unsigned long long*>(peer_buf(table1.size() * 8))))
                        return fail("out of device memory loading layer " + std::to_string(l) + "'s peer expert table");
                    cudaSetDevice(peer_device_);
                    const cudaError_t te = cudaMemcpy(wp.blob_table, table1.data(), table1.size() * 8, cudaMemcpyHostToDevice);
                    cudaSetDevice(device_);
                    if (te != cudaSuccess)
                        return fail("copying layer " + std::to_string(l) + "'s peer expert table failed");
                    continue;
                }
                const int n0 = tp2_n0_experts_, n1 = tp2_n1_experts_;
                const uint64_t eb0 = (uint64_t) n0 * w.expert_stride;
                const uint64_t eb1 = (uint64_t) n1 * w.expert_stride;
                if (!(w.experts = device_buf(eb0 + past)) || !(wp.experts = peer_buf(eb1 + past)))
                    return fail("out of device memory loading layer " + std::to_string(l) + "'s TP2/EP2 experts");
                if (w.expert_stride != el.blob_bytes) {
                    cudaMemset(w.experts, 0, eb0 + past);
                    cudaSetDevice(peer_device_);
                    cudaMemset(wp.experts, 0, eb1 + past);
                    cudaSetDevice(device_);
                } else if (past) {
                    cudaMemset(w.experts + eb0, 0, past);
                    cudaSetDevice(peer_device_);
                    cudaMemset(wp.experts + eb1, 0, past);
                    cudaSetDevice(device_);
                }
                std::vector<unsigned long long> table1((size_t) g.n_expert, 0ull);
                for (int e = 0; e < g.n_expert; ++e) {
                    const int r = tp2_expert_owner(e), sidx = tp2_expert_local_slot(e);
                    uint8_t* dst_base = r ? wp.experts : w.experts;
                    core::LoadItem it;
                    it.file = file;
                    it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    it.bytes = el.blob_bytes;
                    it.dev = dst_base + (uint64_t) sidx * w.expert_stride;
                    it.device = r ? peer_device_ : device_;
                    reads.add(it);
                    if (r == 0) table[(size_t) e] = (unsigned long long) it.dev;
                    else table1[(size_t) e] = (unsigned long long) it.dev;
                }
                experts += eb0 + eb1;
                if (!(w.blob_table = reinterpret_cast<unsigned long long*>(device_buf(table.size() * 8))) ||
                    cudaMemcpy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
                if (!(wp.blob_table = reinterpret_cast<unsigned long long*>(peer_buf(table1.size() * 8))))
                    return fail("out of device memory loading layer " + std::to_string(l) + "'s peer expert table");
                cudaSetDevice(peer_device_);
                const cudaError_t te = cudaMemcpy(wp.blob_table, table1.data(), table1.size() * 8, cudaMemcpyHostToDevice);
                cudaSetDevice(device_);
                if (te != cudaSuccess)
                    return fail("copying layer " + std::to_string(l) + "'s peer expert table failed");
                continue;
            }
#endif
            if (!(w.experts = device_buf(eb + past)))
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            if (past) cudaMemset(w.experts + eb, 0, past);
            if (w.expert_stride == el.blob_bytes) {
                core::LoadItem it;
                it.file = file;
                it.off = pack_.experts_range.offset + el.offset;
                it.bytes = eb;
                it.dev = w.experts;
                it.device = device_;
                reads.add(it);
            } else {
                cudaMemset(w.experts, 0, eb);
                for (int e = 0; e < g.n_expert; ++e) {
                    core::LoadItem it;
                    it.file = file;
                    it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    it.bytes = el.blob_bytes;
                    it.dev = w.experts + (uint64_t) e * w.expert_stride;
                    it.device = device_;
                    reads.add(it);
                }
            }
            experts += eb;
            // the experts' addresses, for the plan
            for (int e = 0; e < g.n_expert; ++e) table[(size_t) e] = (unsigned long long) (w.experts + (uint64_t) e * w.expert_stride);
        } else {
            // the kept experts in their own backing, the RAM ones' slots over the shared staging; their blobs in pinned RAM
            const int keep = g.n_expert - spill_.n_spill[(size_t) l];
            Range r;
            r.bytes = (eb + kSlotGuard + gran - 1) / gran * gran;
            r.own = ((uint64_t) keep * w.expert_stride + gran - 1) / gran * gran;
            if (!(r.va = core::vmm::reserve(r.bytes))) return fail("cannot reserve the address range of layer " + std::to_string(l) + "'s experts");
            if (r.own && !(r.handle = core::vmm::map(r.va, r.own))) {
                core::vmm::release_range(r.va, r.bytes);
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            }
            for (uint64_t at = r.own; at < r.bytes; at += gran) {
                if (core::vmm::map_handle(r.va + at, gran, staging_[(size_t) ((at - r.own) / gran)])) continue;
                core::vmm::unmap_only(r.va + r.own, at - r.own);
                if (r.handle) core::vmm::unmap(r.va, r.own, r.handle);
                core::vmm::release_range(r.va, r.bytes);
                return fail("cannot map the prompt staging under layer " + std::to_string(l) + "'s experts");
            }
            ranges_.push_back(r);
            w.experts = r.va;
            w.n_spill = spill_.n_spill[(size_t) l];
            uint8_t* host = spill_host_ + host_at[(size_t) l];
            w.spill_host = host;
            unsigned long long host_dev = 0;
            if (cudaHostGetDevicePointer((void**) &host_dev, host, 0) != cudaSuccess) return fail("cannot map the experts' RAM copies");
            if (w.expert_stride != el.blob_bytes && r.own) cudaMemset(w.experts, 0, r.own);
            for (int e = 0; e < g.n_expert; ++e) {
                const int s = slot[(size_t) e];
                core::LoadItem it;
                it.file = file;
                it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                it.bytes = el.blob_bytes;
                if (s < keep) {
                    it.dev = w.experts + (uint64_t) s * w.expert_stride;
                    it.device = device_;
                    table[(size_t) e] = (unsigned long long) it.dev;
                } else {
                    it.host = host + (uint64_t) (s - keep) * w.expert_stride;
                    table[(size_t) e] = host_dev + (uint64_t) (s - keep) * w.expert_stride;
                    host_addr_[(size_t) l * g.n_expert + e] = table[(size_t) e];
                }
                reads.add(it);
            }
            experts += (uint64_t) keep * w.expert_stride;
            int32_t* map = reinterpret_cast<int32_t*>(device_buf((uint64_t) g.n_expert * 4));
            if (!map || cudaMemcpy(map, slot.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory loading layer " + std::to_string(l) + "'s expert slots");
            w.slot_map = map;
        }
        if (!(w.blob_table = reinterpret_cast<unsigned long long*>(device_buf(table.size() * 8))) ||
            cudaMemcpy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
    }
    return {};
}


model::Result InklingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
#if defined(BASALT_HIP)
    if (tp2_ && !full_out_tmp_.empty()) {
        const size_t half_row = (size_t) (1536 / 32 * 34);
        const size_t full_row = half_row * 2;
        const size_t half_bytes = (size_t) pack_.geo.n_embd * half_row;
        void* tmp_half = nullptr;
        if (cudaMalloc(&tmp_half, half_bytes) != cudaSuccess)
            return {model::Status::Error, "inkling2: out of device memory splitting attn_output.weight"};
        for (int l = 0; l < pack_.geo.n_layers; ++l) {
            uint8_t* full = full_out_tmp_[(size_t) l];
            if (!full) continue;
            if (hipMemcpy2D(layers_[(size_t) l].out, half_row, full, full_row, half_row, (size_t) pack_.geo.n_embd,
                            hipMemcpyDeviceToDevice) != hipSuccess ||
                hipMemcpy2D(tmp_half, half_row, full + half_row, full_row, half_row, (size_t) pack_.geo.n_embd,
                            hipMemcpyDeviceToDevice) != hipSuccess ||
                hipMemcpyPeer(peer_layers_[(size_t) l].out, peer_device_, tmp_half, device_, half_bytes) != hipSuccess) {
                cudaFree(tmp_half);
                return {model::Status::Error, "inkling2: splitting attn_output.weight failed"};
            }
            cudaFree(full);
            full_out_tmp_[(size_t) l] = nullptr;
        }
        cudaFree(tmp_half);
        full_out_tmp_.clear();
    }
    if (tp2_ && head_peer_) {
        const size_t copy_bytes = (size_t) ((uint64_t) head_v1_ * kQ8Row);
        if (hipMemcpyPeer(head_peer_, peer_device_, head_ + (uint64_t) head_v0_ * kQ8Row, device_, copy_bytes) != hipSuccess)
            return {model::Status::Error, "inkling2: copying peer lm_head shard failed"};
    }
    // Opt-in flash Coda (layers 20..23) Q8_0 -> official NVFP4 SoA repack on DEV0 & DEV1 BEFORE hipMemcpyPeer
    // and BEFORE q8_layers -> experts_fp8 shadow conversion (frees old Q8_0 buffers to save ~1 GiB).
    {
        bool want_flash_coda_nvfp4 = false;
        if (const char* env = std::getenv("BASALT_FLASH_CODA_NVFP4")) {
            want_flash_coda_nvfp4 = (env[0] == '1' && env[1] == '\0');
        }
        if (want_flash_coda_nvfp4 && pack_.geo.n_embd == kNvfp4Width && pack_.geo.n_ff_exp == kNvfp4FF) {
            int coda_mask = 15;
            if (const char* env = std::getenv("BASALT_FLASH_CODA_MASK")) {
                char* end = nullptr;
                const long v = std::strtol(env, &end, 10);
                if (end != env && *end == '\0' && v >= 1 && v <= 15) {
                    coda_mask = static_cast<int>(v);
                } else {
                    basalt::log::warn("basalt inkling2",
                                      "BASALT_FLASH_CODA_MASK='%s' invalid (expected 1..15); using 15", env);
                }
            }
            int quant_mode = 0;
            if (const char* env = std::getenv("BASALT_FLASH_CODA_QUANT_MODE")) {
                char* end = nullptr;
                const long v = std::strtol(env, &end, 10);
                if (end != env && *end == '\0' && v >= 0 && v <= 2) {
                    quant_mode = static_cast<int>(v);
                } else {
                    basalt::log::warn("basalt inkling2",
                                      "BASALT_FLASH_CODA_QUANT_MODE='%s' invalid (expected 0..2); using 0", env);
                }
            }
            std::vector<int> coda_layers;
            for (int l = 20; l <= 23 && l < pack_.geo.n_layers; ++l) {
                if (((coda_mask >> (l - 20)) & 1) == 0) continue;
                const LayerWeights& w = layers_[(size_t) l];
                if ((w.gu_type == 8 || w.gu_type == kTypeMxfp8) && w.d_type == w.gu_type && !w.slot_map &&
                    w.n_spill == 0 && w.experts != nullptr) {
                    coda_layers.push_back(l);
                }
            }
            if (!coda_layers.empty()) {
                const int n_exp = pack_.geo.n_expert;
                const int n_local0 = (tp2_ && !tp2_rep_experts_) ? tp2_n0_experts_ : n_exp;
                const int n_local1 = (tp2_ && !tp2_rep_experts_) ? tp2_n1_experts_ : n_exp;
                const size_t nv_stride = kNvfp4BlobBytes;
                const size_t per_layer0 = (size_t) n_local0 * nv_stride;
                const size_t per_layer1 = (size_t) n_local1 * nv_stride;
                auto free_from = [&](std::vector<void*>& vec, void* ptr) {
                    if (!ptr) return;
                    auto it = std::find(vec.begin(), vec.end(), ptr);
                    if (it != vec.end()) vec.erase(it);
                    cudaFree(ptr);
                };
                uint64_t saved_bytes = 0;
                int converted_layers = 0;
                for (int l : coda_layers) {
                    LayerWeights& w = layers_[(size_t) l];
                    const bool is_mx8 = (w.gu_type == kTypeMxfp8);
                    const bk::NativeExpertLayout Lsrc =
                        bk::native_expert_layout(w.gu_type, w.d_type, kNvfp4Width, kNvfp4FF);
                    auto convert_coda = [&](const uint8_t* src, size_t src_stride, uint8_t* dst, int n_exp_local) {
                        if (is_mx8) {
                            mxfp8_experts_to_nvfp4_soa_hip(src, src_stride, Lsrc.up_off, Lsrc.down_off, dst, nv_stride,
                                                           n_exp_local, nullptr, quant_mode);
                        } else {
                            q8_0_experts_to_nvfp4_soa_hip(src, src_stride, Lsrc.up_off, Lsrc.down_off, dst, nv_stride,
                                                          n_exp_local, nullptr, quant_mode);
                        }
                    };
                    uint8_t* new_e0 = nullptr;
                    if (cudaMalloc(&new_e0, per_layer0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        basalt::log::warn("basalt inkling2",
                                          "BASALT_FLASH_CODA_NVFP4: out of device memory on layer %d; stopping conversion",
                                          l);
                        break;
                    }
                    convert_coda(w.experts, w.expert_stride, new_e0, n_local0);
                    uint8_t* new_e1 = nullptr;
                    bool peer_ok = true;
                    if (tp2_) {
                        cudaSetDevice(peer_device_);
                        if (cudaMalloc(&new_e1, per_layer1) != cudaSuccess) {
                            (void) cudaGetLastError();
                            peer_ok = false;
                        } else if (!tp2_rep_experts_) {
                            const LayerWeights& wp = peer_layers_[(size_t) l];
                            convert_coda(wp.experts, wp.expert_stride, new_e1, n_local1);
                        }
                        cudaSetDevice(device_);
                    }
                    if (!peer_ok) {
                        cudaFree(new_e0);
                        basalt::log::warn("basalt inkling2",
                                          "BASALT_FLASH_CODA_NVFP4: out of peer memory on layer %d; stopping conversion",
                                          l);
                        break;
                    }
                    cudaDeviceSynchronize();
                    if (tp2_) {
                        cudaSetDevice(peer_device_);
                        cudaDeviceSynchronize();
                        cudaSetDevice(device_);
                    }
                    if (tp2_) {
                        LayerWeights& wp = peer_layers_[(size_t) l];
                        std::vector<unsigned long long> t1((size_t) n_exp, 0ull);
                        for (int e = 0; e < n_exp; ++e) {
                            if (tp2_rep_experts_ || tp2_expert_owner(e) == 1) {
                                const int s = tp2_expert_local_slot(e);
                                t1[(size_t) e] = reinterpret_cast<unsigned long long>(new_e1 + (size_t) s * nv_stride);
                            }
                        }
                        cudaSetDevice(peer_device_);
                        const cudaError_t pe = cudaMemcpy(wp.blob_table, t1.data(),
                                                          t1.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice);
                        cudaSetDevice(device_);
                        if (pe != cudaSuccess) {
                            cudaFree(new_e0);
                            cudaSetDevice(peer_device_);
                            cudaFree(new_e1);
                            cudaSetDevice(device_);
                            break;
                        }
                    }
                    std::vector<unsigned long long> t0((size_t) n_exp, 0ull);
                    for (int e = 0; e < n_exp; ++e) {
                        if (!tp2_ || tp2_expert_owner(e) != 1) {
                            const int s = tp2_ ? tp2_expert_local_slot(e) : e;
                            t0[(size_t) e] = reinterpret_cast<unsigned long long>(new_e0 + (size_t) s * nv_stride);
                        }
                    }
                    if (cudaMemcpy(w.blob_table, t0.data(), t0.size() * sizeof(unsigned long long),
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaFree(new_e0);
                        if (new_e1) {
                            cudaSetDevice(peer_device_);
                            cudaFree(new_e1);
                            cudaSetDevice(device_);
                        }
                        break;
                    }
                    const size_t old_stride = w.expert_stride;
                    if (tp2_) {
                        LayerWeights& wp = peer_layers_[(size_t) l];
                        uint8_t* old_e1 = wp.experts;
                        wp.experts = new_e1;
                        wp.expert_stride = nv_stride;
                        wp.blob_bytes = nv_stride;
                        wp.gu_type = kTypeNvfp4;
                        wp.d_type = kTypeNvfp4;
                        wp.nvfp4_soa_ = true;
                        cudaSetDevice(peer_device_);
                        free_from(peer_dev_, old_e1);
                        peer_dev_.push_back(new_e1);
                        cudaSetDevice(device_);
                        saved_bytes += (size_t) n_local1 * old_stride - per_layer1;
                    }
                    uint8_t* old_e0 = w.experts;
                    saved_bytes += (size_t) n_local0 * old_stride - per_layer0;
                    w.experts = new_e0;
                    w.expert_stride = nv_stride;
                    w.blob_bytes = nv_stride;
                    w.gu_type = kTypeNvfp4;
                    w.d_type = kTypeNvfp4;
                    w.nvfp4_soa_ = true;
                    free_from(dev_, old_e0);
                    dev_.push_back(new_e0);
                    if ((size_t) l < desc_.expert_gate_up_type.size()) desc_.expert_gate_up_type[(size_t) l] = kTypeNvfp4;
                    if ((size_t) l < desc_.expert_down_type.size()) desc_.expert_down_type[(size_t) l] = kTypeNvfp4;
                    ++converted_layers;
                }
                basalt::log::info(
                    "basalt inkling2",
                    "BASALT_FLASH_CODA_NVFP4: converted %d coda Q8_0 layers (mask=%d, quant_mode=%d) to NVFP4 SoA (saved %.1f MiB)",
                    converted_layers, coda_mask, quant_mode, (double) saved_bytes / (double) kMiB);
            }
        }
    }
    // In-place gfx1201 SoA repack of resident NVFP4 expert layers BEFORE hipMemcpyPeer so GPU 1 receives SoA directly.
    {
        bool want_nvfp4_soa = true;
        if (const char* env = std::getenv("BASALT_NVFP4_SOA")) {
            want_nvfp4_soa = !(env[0] == '0' && env[1] == '\0');
        }
        if (want_nvfp4_soa && pack_.geo.n_embd == kNvfp4Width && pack_.geo.n_ff_exp == kNvfp4FF) {
            std::vector<int> nvfp4_layers;
            size_t max_stride = 0;
            for (int l = 0; l < pack_.geo.n_layers; ++l) {
                const LayerWeights& w = layers_[(size_t) l];
                if (w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && !w.nvfp4_soa_ && !w.slot_map &&
                    w.n_spill == 0 && w.experts != nullptr && w.expert_stride >= kNvfp4BlobBytes) {
                    nvfp4_layers.push_back(l);
                    max_stride = std::max(max_stride, w.expert_stride);
                }
            }
            if (!nvfp4_layers.empty()) {
                const int n_local0 = (tp2_ && !tp2_rep_experts_) ? tp2_n0_experts_ : pack_.geo.n_expert;
                const int n_local1 = (tp2_ && !tp2_rep_experts_) ? tp2_n1_experts_ : pack_.geo.n_expert;
                size_t tmp_bytes = (size_t) n_local0 * max_stride;
                uint8_t* tmp_buf = nullptr;
                if (cudaMalloc(&tmp_buf, tmp_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    tmp_bytes = std::max(max_stride, std::min(tmp_bytes, (size_t) (64ull * kMiB)));
                    if (cudaMalloc(&tmp_buf, tmp_bytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        tmp_bytes = max_stride;
                        if (cudaMalloc(&tmp_buf, tmp_bytes) != cudaSuccess) {
                            (void) cudaGetLastError();
                            tmp_buf = nullptr;
                        }
                    }
                }
                if (tmp_buf) {
                    for (int l : nvfp4_layers) {
                        LayerWeights& w = layers_[(size_t) l];
                        nvfp4_repack_layer_soa_hip(w.experts, w.expert_stride, n_local0, tmp_buf, tmp_bytes, nullptr);
                        w.nvfp4_soa_ = true;
                    }
                    cudaDeviceSynchronize();
                    cudaFree(tmp_buf);
                    if (tp2_ && !tp2_rep_experts_) {
                        cudaSetDevice(peer_device_);
                        uint8_t* ptmp = nullptr;
                        size_t ptmp_bytes = (size_t) n_local1 * max_stride;
                        if (cudaMalloc(&ptmp, ptmp_bytes) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ptmp_bytes = max_stride;
                            if (cudaMalloc(&ptmp, ptmp_bytes) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ptmp = nullptr;
                            }
                        }
                        if (ptmp) {
                            for (int l : nvfp4_layers) {
                                LayerWeights& wp = peer_layers_[(size_t) l];
                                nvfp4_repack_layer_soa_hip(wp.experts, wp.expert_stride, n_local1, ptmp, ptmp_bytes,
                                                           nullptr);
                                wp.nvfp4_soa_ = true;
                            }
                            cudaDeviceSynchronize();
                            cudaFree(ptmp);
                        }
                        cudaSetDevice(device_);
                    }
                    basalt::log::info("basalt inkling2",
                                      "repacked %d NVFP4 MoE layers to gfx1201 SoA in-place (0 extra VRAM)",
                                      (int) nvfp4_layers.size());
                }
            }
        }
    }
    if (tp2_ && tp2_rep_experts_) {
        for (int l = 0; l < pack_.geo.n_layers; ++l) {
            const size_t bytes = (size_t) pack_.geo.n_expert * layers_[(size_t) l].expert_stride;
            if (hipMemcpyPeer(peer_layers_[(size_t) l].experts, peer_device_, layers_[(size_t) l].experts, device_, bytes) !=
                hipSuccess)
                return {model::Status::Error, "inkling2: copying peer replicated experts failed"};
            peer_layers_[(size_t) l].nvfp4_soa_ = layers_[(size_t) l].nvfp4_soa_;
        }
    }
    if (tp2_) {
        if (hipSetDevice(device_) != hipSuccess || hipDeviceSynchronize() != hipSuccess ||
            hipSetDevice(peer_device_) != hipSuccess || hipDeviceSynchronize() != hipSuccess ||
            hipSetDevice(device_) != hipSuccess)
            return {model::Status::Error, "inkling2: synchronizing peer weight copies failed"};
    }
#endif
    if (dspark_) {   // DSPARK HOOK: the drafter's head folds, once the reads have landed
        if (model::Result r = dspark_->finish(head_, embd_dev_, embed_norm_, nullptr, pack_.geo.rms_eps); !r.ok()) return r;
#if defined(BASALT_HIP)
        if (tp2_)
            if (model::Result r = dspark_->init_peer(device_, peer_device_); !r.ok()) return r;
#endif
    }
#if defined(BASALT_HIP)
    const uint64_t vmm_gran = core::vmm::supported() ? core::vmm::granularity() : 1ull;
    const int kvh_card = tp2_ ? (kKvHeads / 2) : kKvHeads;
    auto unbacked_kv_reserve = [&](int gpu) -> uint64_t {
        if (sessions.size() != 1) return 0ull;
        const uint64_t draft =
            (dspark_ && (gpu == 0 || !pack_.dflash2.present))
                ? dspark_pool_bytes(pack_, ctx_, vmm_gran, int8_, gpu, tp2_, fp8_)
                : 0ull;
        const uint64_t want_pool = pool_bytes(pack_.geo, ctx_, fp8_, int8_, vmm_gran, kvh_card) + draft;
        const uint64_t taken = kv_pool_[gpu].taken();
        return want_pool > taken ? (want_pool - taken) : 0ull;
    };
    const uint64_t kv_res0 = unbacked_kv_reserve(0);
    const uint64_t kv_res1 = tp2_ ? unbacked_kv_reserve(1) : 0ull;
    const uint64_t post_res0 =
        post_attach_reserve_bytes(pack_, ctx_, fp8_, tp2_, dspark_ != nullptr, sessions.size(), 0) + kv_res0;
    const uint64_t post_res1 =
        post_attach_reserve_bytes(pack_, ctx_, fp8_, tp2_, dspark_ != nullptr, sessions.size(), 1) + kv_res1;
    {
        bool enable_fp8 = true;
        if (const char* env = std::getenv("BASALT_Q8_PREFILL_FP8")) enable_fp8 = !(env[0] == '0' && env[1] == '\0');
        const int E = pack_.geo.n_embd;
        const int proj_rows = tp2_ ? (kProj / 2) : kProj;
        const int out_cols = tp2_ ? ((kHeads / 2) * kHeadDim) : (kHeads * kHeadDim);
        if (enable_fp8 && E > 0 && (E % 64) == 0 && (out_cols % 64) == 0) {
            const uint64_t per_layer = (uint64_t) proj_rows * (uint64_t) E + (uint64_t) proj_rows * 4ull +
                                       (uint64_t) E * (uint64_t) out_cols + (uint64_t) E * 4ull;
            const uint64_t need = (uint64_t) pack_.geo.n_layers * per_layer;
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            bool mem_ok = f0 >= need + post_res0 + vision_room_ + 512ull * kMiB;
            if (tp2_ && mem_ok) {
                size_t f1 = 0, t1 = 0;
                cudaSetDevice(peer_device_);
                cudaMemGetInfo(&f1, &t1);
                cudaSetDevice(device_);
                mem_ok = f1 >= need + post_res1 + 512ull * kMiB;
            }
            if (mem_ok) {
                std::vector<void*> tmp0, tmp1;
                auto alloc_on = [&](int target_dev, std::vector<void*>& vec, size_t bytes) -> void* {
                    void* p = nullptr;
                    if (target_dev != device_) cudaSetDevice(target_dev);
                    const cudaError_t e = cudaMalloc(&p, bytes);
                    if (target_dev != device_) cudaSetDevice(device_);
                    if (e != cudaSuccess) return nullptr;
                    vec.push_back(p);
                    return p;
                };
                bool alloc_ok = true;
                for (int l = 0; l < pack_.geo.n_layers && alloc_ok; ++l) {
                    LayerWeights& w = layers_[(size_t) l];
                    w.proj_fp8 = static_cast<uint8_t*>(alloc_on(device_, tmp0, (size_t) proj_rows * E));
                    w.proj_fp8_scale = static_cast<float*>(alloc_on(device_, tmp0, (size_t) proj_rows * sizeof(float)));
                    w.out_fp8 = static_cast<uint8_t*>(alloc_on(device_, tmp0, (size_t) E * out_cols));
                    w.out_fp8_scale = static_cast<float*>(alloc_on(device_, tmp0, (size_t) E * sizeof(float)));
                    if (!w.proj_fp8 || !w.proj_fp8_scale || !w.out_fp8 || !w.out_fp8_scale) alloc_ok = false;
                    if (tp2_ && alloc_ok) {
                        LayerWeights& wp = peer_layers_[(size_t) l];
                        wp.proj_fp8 = static_cast<uint8_t*>(alloc_on(peer_device_, tmp1, (size_t) proj_rows * E));
                        wp.proj_fp8_scale =
                            static_cast<float*>(alloc_on(peer_device_, tmp1, (size_t) proj_rows * sizeof(float)));
                        wp.out_fp8 = static_cast<uint8_t*>(alloc_on(peer_device_, tmp1, (size_t) E * out_cols));
                        wp.out_fp8_scale =
                            static_cast<float*>(alloc_on(peer_device_, tmp1, (size_t) E * sizeof(float)));
                        if (!wp.proj_fp8 || !wp.proj_fp8_scale || !wp.out_fp8 || !wp.out_fp8_scale) alloc_ok = false;
                    }
                }
                if (!alloc_ok) {
                    (void) cudaGetLastError();
                    for (LayerWeights& w : layers_) {
                        w.proj_fp8 = w.out_fp8 = nullptr;
                        w.proj_fp8_scale = w.out_fp8_scale = nullptr;
                    }
                    for (LayerWeights& wp : peer_layers_) {
                        wp.proj_fp8 = wp.out_fp8 = nullptr;
                        wp.proj_fp8_scale = wp.out_fp8_scale = nullptr;
                    }
                    for (void* p : tmp0) cudaFree(p);
                    if (tp2_ && !tmp1.empty()) {
                        cudaSetDevice(peer_device_);
                        for (void* p : tmp1) cudaFree(p);
                        cudaSetDevice(device_);
                    }
                } else {
                    dev_.insert(dev_.end(), tmp0.begin(), tmp0.end());
                    peer_dev_.insert(peer_dev_.end(), tmp1.begin(), tmp1.end());
                    for (int l = 0; l < pack_.geo.n_layers; ++l) {
                        const LayerWeights& w = layers_[(size_t) l];
                        prefill::q8hip::q8_0_to_fp8_rows(w.proj, w.proj_fp8, w.proj_fp8_scale, proj_rows, E, nullptr);
                        prefill::q8hip::q8_0_to_fp8_rows(w.out, w.out_fp8, w.out_fp8_scale, E, out_cols, nullptr);
                    }
                    if (tp2_) {
                        cudaSetDevice(peer_device_);
                        for (int l = 0; l < pack_.geo.n_layers; ++l) {
                            const LayerWeights& wp = peer_layers_[(size_t) l];
                            prefill::q8hip::q8_0_to_fp8_rows(wp.proj, wp.proj_fp8, wp.proj_fp8_scale, proj_rows, E,
                                                             nullptr);
                            prefill::q8hip::q8_0_to_fp8_rows(wp.out, wp.out_fp8, wp.out_fp8_scale, E, out_cols,
                                                             nullptr);
                        }
                        cudaDeviceSynchronize();
                        cudaSetDevice(device_);
                    }
                    cudaDeviceSynchronize();
                    basalt::log::info("basalt inkling2",
                                      "pre-quantized FP8 dense shadow weights ready (%.1f MiB/card)",
                                      (double) need / (double) kMiB);
                    bool want_q8_moe_fp8 = true;
                    if (const char* env = std::getenv("BASALT_Q8_MOE_FP8_SHADOW")) {
                        want_q8_moe_fp8 = !(env[0] == '0' && env[1] == '\0');
                    }
                    const int F = pack_.geo.n_ff_exp;
                    if (want_q8_moe_fp8 && flags_.diag_dump.empty() && E > 0 && F > 0 && (E % 64) == 0 && (F % 64) == 0) {
                        std::vector<int> q8_layers;
                        for (int l = 0; l < pack_.geo.n_layers; ++l) {
                            const LayerWeights& w = layers_[(size_t) l];
                            if (w.gu_type == 8 && w.d_type == 8 && !w.slot_map && w.n_spill == 0) {
                                q8_layers.push_back(l);
                            }
                        }
                        if (!q8_layers.empty()) {
                            const int n_local0 = (tp2_ && !tp2_rep_experts_) ? tp2_n0_experts_ : pack_.geo.n_expert;
                            const int n_local1 = (tp2_ && !tp2_rep_experts_) ? tp2_n1_experts_ : pack_.geo.n_expert;
                            const size_t fp8_stride = (size_t) 3 * (size_t) F * (size_t) E;
                            const size_t per_layer0 = (size_t) n_local0 * fp8_stride;
                            const size_t per_layer1 = (size_t) n_local1 * fp8_stride;
                            const uint64_t need_moe0 = (uint64_t) q8_layers.size() * (uint64_t) per_layer0;
                            const uint64_t need_moe1 = (uint64_t) q8_layers.size() * (uint64_t) per_layer1;
                            size_t f0 = 0, t0 = 0;
                            cudaMemGetInfo(&f0, &t0);
                            bool moe_mem_ok = (f0 >= need_moe0 + post_res0 + vision_room_ + 1024ull * kMiB);
                            if (tp2_ && moe_mem_ok) {
                                size_t f1 = 0, t1 = 0;
                                cudaSetDevice(peer_device_);
                                cudaMemGetInfo(&f1, &t1);
                                cudaSetDevice(device_);
                                moe_mem_ok = (f1 >= need_moe1 + post_res1 + 1024ull * kMiB);
                            }
                            if (moe_mem_ok) {
                                std::vector<void*> mtmp0, mtmp1;
                                const bk::NativeExpertLayout L = bk::native_expert_layout(8, 8, E, F);
                                bool q8_ok = true;
                                const size_t tab_bytes = (size_t) pack_.geo.n_expert * sizeof(unsigned long long);
                                for (int l : q8_layers) {
                                    LayerWeights& w = layers_[(size_t) l];
                                    w.experts_fp8 = static_cast<uint8_t*>(alloc_on(device_, mtmp0, per_layer0));
                                    w.expert_fp8_stride = fp8_stride;
                                    w.blob_table_fp8 =
                                        static_cast<unsigned long long*>(alloc_on(device_, mtmp0, tab_bytes));
                                    if (!w.experts_fp8 || !w.blob_table_fp8) {
                                        q8_ok = false;
                                        break;
                                    }
                                    if (tp2_) {
                                        LayerWeights& wp = peer_layers_[(size_t) l];
                                        wp.experts_fp8 = static_cast<uint8_t*>(alloc_on(peer_device_, mtmp1, per_layer1));
                                        wp.expert_fp8_stride = fp8_stride;
                                        wp.blob_table_fp8 =
                                            static_cast<unsigned long long*>(alloc_on(peer_device_, mtmp1, tab_bytes));
                                        if (!wp.experts_fp8 || !wp.blob_table_fp8) {
                                            q8_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (!q8_ok) {
                                    (void) cudaGetLastError();
                                    for (int l : q8_layers) {
                                        layers_[(size_t) l].experts_fp8 = nullptr;
                                        layers_[(size_t) l].expert_fp8_stride = 0;
                                        layers_[(size_t) l].blob_table_fp8 = nullptr;
                                        if (tp2_) {
                                            peer_layers_[(size_t) l].experts_fp8 = nullptr;
                                            peer_layers_[(size_t) l].expert_fp8_stride = 0;
                                            peer_layers_[(size_t) l].blob_table_fp8 = nullptr;
                                        }
                                    }
                                    for (void* p : mtmp0) cudaFree(p);
                                    if (tp2_ && !mtmp1.empty()) {
                                        cudaSetDevice(peer_device_);
                                        for (void* p : mtmp1) cudaFree(p);
                                        cudaSetDevice(device_);
                                    }
                                } else {
                                    std::vector<unsigned long long> ftab((size_t) pack_.geo.n_expert, 0ull);
                                    for (int l : q8_layers) {
                                        const LayerWeights& w = layers_[(size_t) l];
                                        prefill::q8hip::q8_0_experts_to_fp8(w.experts, w.expert_stride, L.up_off,
                                                                            L.down_off, w.experts_fp8,
                                                                            w.expert_fp8_stride, n_local0, E, F, nullptr);
                                        for (int e = 0; e < pack_.geo.n_expert; ++e) {
                                            if (!tp2_ || tp2_rep_experts_) {
                                                ftab[(size_t) e] = (unsigned long long) (w.experts_fp8 +
                                                                                         (size_t) e * w.expert_fp8_stride);
                                            } else {
                                                ftab[(size_t) e] =
                                                    (tp2_expert_owner(e) == 0)
                                                        ? (unsigned long long) (w.experts_fp8 +
                                                                                (size_t) tp2_expert_local_slot(e) *
                                                                                    w.expert_fp8_stride)
                                                        : 0ull;
                                            }
                                        }
                                        cudaMemcpy(w.blob_table_fp8, ftab.data(), tab_bytes, cudaMemcpyHostToDevice);
                                    }
                                    cudaDeviceSynchronize();
                                    if (tp2_) {
                                        cudaSetDevice(peer_device_);
                                        for (int l : q8_layers) {
                                            const LayerWeights& wp = peer_layers_[(size_t) l];
                                            prefill::q8hip::q8_0_experts_to_fp8(wp.experts, wp.expert_stride, L.up_off,
                                                                                L.down_off, wp.experts_fp8,
                                                                                wp.expert_fp8_stride, n_local1, E, F,
                                                                                nullptr);
                                            for (int e = 0; e < pack_.geo.n_expert; ++e) {
                                                if (tp2_rep_experts_) {
                                                    ftab[(size_t) e] =
                                                        (unsigned long long) (wp.experts_fp8 +
                                                                              (size_t) e * wp.expert_fp8_stride);
                                                } else {
                                                    ftab[(size_t) e] =
                                                        (tp2_expert_owner(e) == 1)
                                                            ? (unsigned long long) (wp.experts_fp8 +
                                                                                    (size_t) tp2_expert_local_slot(e) *
                                                                                        wp.expert_fp8_stride)
                                                            : 0ull;
                                                }
                                            }
                                            cudaMemcpy(wp.blob_table_fp8, ftab.data(), tab_bytes,
                                                       cudaMemcpyHostToDevice);
                                        }
                                        cudaDeviceSynchronize();
                                        cudaSetDevice(device_);
                                    }
                                    dev_.insert(dev_.end(), mtmp0.begin(), mtmp0.end());
                                    peer_dev_.insert(peer_dev_.end(), mtmp1.begin(), mtmp1.end());
                                    if (tp2_ && need_moe0 != need_moe1) {
                                        basalt::log::info("basalt inkling2",
                                                          "pre-quantized FP8 Q8_0-MoE shadow weights ready (%d layers, %.1f + %.1f MiB)",
                                                          (int) q8_layers.size(), (double) need_moe0 / (double) kMiB,
                                                          (double) need_moe1 / (double) kMiB);
                                    } else {
                                        basalt::log::info("basalt inkling2",
                                                          "pre-quantized FP8 Q8_0-MoE shadow weights ready (%d layers, %.1f MiB/card)",
                                                          (int) q8_layers.size(), (double) need_moe0 / (double) kMiB);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    {
        bool want_soa_dense = true;
        if (const char* env = std::getenv("BASALT_DECODE_SOA_DENSE")) {
            want_soa_dense = !(env[0] == '0' && env[1] == '\0');
        }
        const int E = pack_.geo.n_embd;
        const int proj_rows = tp2_ ? (kProj / 2) : kProj;
        const int out_cols = tp2_ ? ((kHeads / 2) * kHeadDim) : (kHeads * kHeadDim);
        if (want_soa_dense && E == kWidth && (out_cols % 32) == 0) {
            const size_t proj_b = q8_0_soa_bytes(proj_rows, E);
            const size_t out_b = q8_0_soa_bytes(E, out_cols);
            const uint64_t need_soa = (uint64_t) pack_.geo.n_layers * ((uint64_t) proj_b + (uint64_t) out_b);
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            bool soa_mem_ok = (f0 >= need_soa + post_res0 + vision_room_ + 512ull * kMiB);
            if (tp2_ && soa_mem_ok) {
                size_t f1 = 0, t1 = 0;
                cudaSetDevice(peer_device_);
                cudaMemGetInfo(&f1, &t1);
                cudaSetDevice(device_);
                soa_mem_ok = (f1 >= need_soa + post_res1 + 512ull * kMiB);
            }
            if (soa_mem_ok) {
                std::vector<void*> stmp0, stmp1;
                auto alloc_on = [&](int target_dev, std::vector<void*>& vec, size_t bytes) -> void* {
                    void* p = nullptr;
                    if (target_dev != device_) cudaSetDevice(target_dev);
                    const cudaError_t e = cudaMalloc(&p, bytes);
                    if (target_dev != device_) cudaSetDevice(device_);
                    if (e != cudaSuccess) return nullptr;
                    vec.push_back(p);
                    return p;
                };
                bool soa_ok = true;
                for (int l = 0; l < pack_.geo.n_layers && soa_ok; ++l) {
                    LayerWeights& w = layers_[(size_t) l];
                    w.proj_q8_soa = alloc_on(device_, stmp0, proj_b);
                    w.out_q8_soa = alloc_on(device_, stmp0, out_b);
                    if (!w.proj_q8_soa || !w.out_q8_soa) soa_ok = false;
                    if (tp2_ && soa_ok) {
                        LayerWeights& wp = peer_layers_[(size_t) l];
                        wp.proj_q8_soa = alloc_on(peer_device_, stmp1, proj_b);
                        wp.out_q8_soa = alloc_on(peer_device_, stmp1, out_b);
                        if (!wp.proj_q8_soa || !wp.out_q8_soa) soa_ok = false;
                    }
                }
                if (!soa_ok) {
                    (void) cudaGetLastError();
                    for (LayerWeights& w : layers_) w.proj_q8_soa = w.out_q8_soa = nullptr;
                    for (LayerWeights& wp : peer_layers_) wp.proj_q8_soa = wp.out_q8_soa = nullptr;
                    for (void* p : stmp0) cudaFree(p);
                    if (tp2_ && !stmp1.empty()) {
                        cudaSetDevice(peer_device_);
                        for (void* p : stmp1) cudaFree(p);
                        cudaSetDevice(device_);
                    }
                } else {
                    for (int l = 0; l < pack_.geo.n_layers; ++l) {
                        const LayerWeights& w = layers_[(size_t) l];
                        q8_0_repack_soa_hip(w.proj, w.proj_q8_soa, proj_rows, E, nullptr);
                        q8_0_repack_soa_hip(w.out, w.out_q8_soa, E, out_cols, nullptr);
                    }
                    cudaDeviceSynchronize();
                    if (tp2_) {
                        cudaSetDevice(peer_device_);
                        for (int l = 0; l < pack_.geo.n_layers; ++l) {
                            const LayerWeights& wp = peer_layers_[(size_t) l];
                            q8_0_repack_soa_hip(wp.proj, wp.proj_q8_soa, proj_rows, E, nullptr);
                            q8_0_repack_soa_hip(wp.out, wp.out_q8_soa, E, out_cols, nullptr);
                        }
                        cudaDeviceSynchronize();
                        cudaSetDevice(device_);
                    }
                    dev_.insert(dev_.end(), stmp0.begin(), stmp0.end());
                    peer_dev_.insert(peer_dev_.end(), stmp1.begin(), stmp1.end());
                    basalt::log::info("basalt inkling2",
                                      "repacked SoA Q8_0 dense decode weights ready (%.1f MiB/card)",
                                      (double) need_soa / (double) kMiB);
                }
            }
        }
    }
    {
        bool want_soa_head = true;
        if (const char* env = std::getenv("BASALT_DECODE_SOA_HEAD")) {
            want_soa_head = !(env[0] == '0' && env[1] == '\0');
        }
        const int E = pack_.geo.n_embd;
        if (want_soa_head && E == kWidth && head_ != nullptr &&
            (!tp2_ || (head_peer_ != nullptr && head_v0_ > 0 && head_v1_ > 0))) {
            const int v0 = tp2_ ? static_cast<int>(head_v0_) : pack_.geo.n_vocab;
            const int v1 = tp2_ ? static_cast<int>(head_v1_) : 0;
            const size_t b0 = q8_0_soa_bytes(v0, E);
            const size_t b1 = tp2_ ? q8_0_soa_bytes(v1, E) : 0;
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            bool mem_ok = (b0 > 0 && f0 >= b0 + post_res0 + vision_room_ + 512ull * kMiB);
            if (tp2_ && mem_ok) {
                size_t f1 = 0, t1 = 0;
                cudaSetDevice(peer_device_);
                cudaMemGetInfo(&f1, &t1);
                cudaSetDevice(device_);
                mem_ok = (b1 > 0 && f1 >= b1 + post_res1 + 512ull * kMiB);
            }
            if (mem_ok) {
                if (cudaMalloc(&head_q8_soa_, b0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    head_q8_soa_ = nullptr;
                }
                if (tp2_ && head_q8_soa_ != nullptr) {
                    cudaSetDevice(peer_device_);
                    if (cudaMalloc(&head_peer_q8_soa_, b1) != cudaSuccess) {
                        (void) cudaGetLastError();
                        head_peer_q8_soa_ = nullptr;
                    }
                    cudaSetDevice(device_);
                    if (!head_peer_q8_soa_) {
                        cudaFree(head_q8_soa_);
                        head_q8_soa_ = nullptr;
                    }
                }
                if (head_q8_soa_ != nullptr) {
                    q8_0_repack_soa_hip(head_, head_q8_soa_, v0, E, nullptr);
                    cudaDeviceSynchronize();
                    if (tp2_) {
                        cudaSetDevice(peer_device_);
                        q8_0_repack_soa_hip(head_peer_, head_peer_q8_soa_, v1, E, nullptr);
                        cudaDeviceSynchronize();
                        cudaSetDevice(device_);
                        basalt::log::info("basalt inkling2",
                                          "repacked SoA Q8_0 LM head ready (%.1f + %.1f MiB)",
                                          (double) b0 / (double) kMiB, (double) b1 / (double) kMiB);
                    } else {
                        basalt::log::info("basalt inkling2",
                                          "repacked SoA Q8_0 LM head ready (%.1f MiB)",
                                          (double) b0 / (double) kMiB);
                    }
                    auto check_pair_mem = [&](size_t bytes0, size_t bytes1) {
                        size_t lf0 = 0, lt0 = 0;
                        cudaMemGetInfo(&lf0, &lt0);
                        if (bytes0 == 0 || lf0 < bytes0 + post_res0 + vision_room_ + 512ull * kMiB) return false;
                        if (tp2_) {
                            size_t lf1 = 0, lt1 = 0;
                            cudaSetDevice(peer_device_);
                            cudaMemGetInfo(&lf1, &lt1);
                            cudaSetDevice(device_);
                            if (bytes1 == 0 || lf1 < bytes1 + post_res1 + 512ull * kMiB) return false;
                        }
                        return true;
                    };
                    auto alloc_pair = [&](size_t bytes0, size_t bytes1, void*& p0, void*& p1) -> bool {
                        if (cudaMalloc(&p0, bytes0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            p0 = nullptr;
                            return false;
                        }
                        if (tp2_) {
                            cudaSetDevice(peer_device_);
                            if (cudaMalloc(&p1, bytes1) != cudaSuccess) {
                                (void) cudaGetLastError();
                                p1 = nullptr;
                            }
                            cudaSetDevice(device_);
                            if (!p1) {
                                cudaFree(p0);
                                p0 = nullptr;
                                return false;
                            }
                        }
                        return true;
                    };
                    bool want_two_stage = true;
                    if (const char* env = std::getenv("BASALT_TWO_STAGE_HEAD")) {
                        want_two_stage = !(env[0] == '0' && env[1] == '\0');
                    }
                    if (want_two_stage) {
                        const size_t pb0 = q8_0_bitplane_bytes(v0, E);
                        const size_t pb1 = tp2_ ? q8_0_bitplane_bytes(v1, E) : 0;
                        if (check_pair_mem(pb0, pb1) && alloc_pair(pb0, pb1, head_q8_p_, head_peer_q8_p_)) {
                            q8_0_pack_bitplane_hip(head_q8_soa_, head_q8_p_, v0, E, nullptr);
                            cudaDeviceSynchronize();
                            if (tp2_) {
                                cudaSetDevice(peer_device_);
                                q8_0_pack_bitplane_hip(head_peer_q8_soa_, head_peer_q8_p_, v1, E, nullptr);
                                cudaDeviceSynchronize();
                                cudaSetDevice(device_);
                            }
                            basalt::log::info("basalt inkling2",
                                              "BASALT_TWO_STAGE_HEAD: packed top-6/low-2 Q8_0 LM head (%.1f%s MiB)",
                                              (double) pb0 / (double) kMiB,
                                              tp2_ ? (" + " + std::to_string((double) pb1 / (double) kMiB)).c_str() : "");
                        }
                    }
                    bool want_flash_screen = false;
                    if (const char* env = std::getenv("BASALT_FLASH_SCREEN_HEAD")) {
                        want_flash_screen = (env[0] == '1' && env[1] == '\0');
                    }
                    if (want_flash_screen) {
                        const size_t sb0 = q8_0_screen_2bit_bytes(v0, E);
                        const size_t sb1 = tp2_ ? q8_0_screen_2bit_bytes(v1, E) : 0;
                        if (check_pair_mem(sb0, sb1) && alloc_pair(sb0, sb1, head_2bit_, head_peer_2bit_)) {
                            q8_0_pack_screen_2bit_hip(head_q8_soa_, head_2bit_, v0, E, nullptr);
                            cudaDeviceSynchronize();
                            if (tp2_) {
                                cudaSetDevice(peer_device_);
                                q8_0_pack_screen_2bit_hip(head_peer_q8_soa_, head_peer_2bit_, v1, E, nullptr);
                                cudaDeviceSynchronize();
                                cudaSetDevice(device_);
                            }
                            basalt::log::info("basalt inkling2",
                                              "BASALT_FLASH_SCREEN_HEAD: packed 2-bit screened LM head (%.1f MiB/card)",
                                              (double) sb0 / (double) kMiB);
                        }
                    }
                }
            }
        }
    }
    {
        bool want_router_bf16 = true;
        if (const char* env = std::getenv("BASALT_ROUTER_BF16")) {
            want_router_bf16 = !(env[0] == '0' && env[1] == '\0');
        }
        const int ne = pack_.geo.n_expert, E = pack_.geo.n_embd, nl = pack_.geo.n_layers;
        if (want_router_bf16 && ne > 0 && E > 0 && nl > 0 && (E % 8) == 0 && flags_.diag_dump.empty()) {
            const size_t per_layer_elems = (size_t) ne * (size_t) E;
            const size_t per_layer_bytes = per_layer_elems * sizeof(uint16_t);
            const uint64_t total_bytes = (uint64_t) nl * (uint64_t) per_layer_bytes;
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            bool mem_ok = (f0 >= total_bytes + post_res0 + vision_room_ + 512ull * kMiB);
            if (tp2_ && mem_ok) {
                size_t f1 = 0, t1 = 0;
                cudaSetDevice(peer_device_);
                cudaMemGetInfo(&f1, &t1);
                cudaSetDevice(device_);
                mem_ok = (f1 >= total_bytes + post_res1 + 512ull * kMiB);
            }
            if (mem_ok) {
                uint8_t* slab0 = nullptr;
                uint8_t* slab1 = nullptr;
                bool alloc_ok = (cudaMalloc(&slab0, total_bytes) == cudaSuccess);
                if (!alloc_ok) (void) cudaGetLastError();
                if (tp2_ && alloc_ok) {
                    cudaSetDevice(peer_device_);
                    if (cudaMalloc(&slab1, total_bytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        alloc_ok = false;
                    }
                    cudaSetDevice(device_);
                }
                if (!alloc_ok) {
                    if (slab0) cudaFree(slab0);
                    if (slab1) {
                        cudaSetDevice(peer_device_);
                        cudaFree(slab1);
                        cudaSetDevice(device_);
                    }
                } else {
                    dev_.push_back(slab0);
                    if (tp2_) peer_dev_.push_back(slab1);
                    std::vector<float> h_f32(per_layer_elems);
                    std::vector<uint16_t> h_bf16(per_layer_elems);
                    bool copy_ok = true;
                    for (int l = 0; l < nl && copy_ok; ++l) {
                        LayerWeights& w = layers_[(size_t) l];
                        if (!w.router ||
                            cudaMemcpy(h_f32.data(), w.router, per_layer_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost) != cudaSuccess) {
                            copy_ok = false;
                            break;
                        }
                        for (size_t i = 0; i < per_layer_elems; ++i) {
                            uint32_t u = 0;
                            std::memcpy(&u, &h_f32[i], 4);
                            if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                                h_bf16[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
                            } else {
                                const uint32_t lsb = (u >> 16) & 1u;
                                h_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
                            }
                        }
                        uint16_t* dst0 = reinterpret_cast<uint16_t*>(slab0 + (size_t) l * per_layer_bytes);
                        if (cudaMemcpy(dst0, h_bf16.data(), per_layer_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            copy_ok = false;
                            break;
                        }
                        w.router_bf16 = dst0;
                        if (tp2_) {
                            uint16_t* dst1 = reinterpret_cast<uint16_t*>(slab1 + (size_t) l * per_layer_bytes);
                            cudaSetDevice(peer_device_);
                            const cudaError_t e =
                                cudaMemcpy(dst1, h_bf16.data(), per_layer_bytes, cudaMemcpyHostToDevice);
                            cudaSetDevice(device_);
                            if (e != cudaSuccess) {
                                copy_ok = false;
                                break;
                            }
                            peer_layers_[(size_t) l].router_bf16 = dst1;
                        }
                    }
                    if (!copy_ok) {
                        (void) cudaGetLastError();
                        for (LayerWeights& w : layers_) w.router_bf16 = nullptr;
                        for (LayerWeights& wp : peer_layers_) wp.router_bf16 = nullptr;
                    } else {
                        basalt::log::info("basalt inkling2",
                                          "packed BF16 shadow router weights ready (%.1f MiB/card)",
                                          (double) total_bytes / (double) kMiB);
                    }
                }
            }
        }
    }
    {
        bool want_pp2 = true;
        if (const char* env = std::getenv("BASALT_TP2_PREFILL_PP2")) {
            want_pp2 = !(env[0] == '0' && env[1] == '\0');
        }
        const int E = pack_.geo.n_embd;
        if (tp2_ && tp2_rep_experts_ && want_pp2 && flags_.diag_dump.empty() && E == kWidth && !layers_.empty() &&
            layers_[0].proj_fp8 != nullptr && !peer_layers_.empty() && peer_layers_[0].proj_fp8 != nullptr) {
            const uint64_t clip_q_bytes = (uint64_t) kHeads * kHeadDim * 4ull;
            const uint64_t clip_r_bytes = (uint64_t) kHeads * kRel * 4ull;
            const uint64_t conv_bytes = 1024ull * kConv * 4ull;
            const uint64_t per_layer_full = (uint64_t) kProj * (uint64_t) E + (uint64_t) kProj * 4ull +
                                            (uint64_t) E * (uint64_t) (kHeads * kHeadDim) + (uint64_t) E * 4ull +
                                            clip_q_bytes + clip_r_bytes + 2ull * conv_bytes;
            const uint64_t need_full = (uint64_t) pack_.geo.n_layers * per_layer_full;
            const uint64_t pp_kv0 = pp2_kv_headroom_bytes(pack_.geo, ctx_, fp8_, tp2_);
            const uint64_t pp_kv1 = pp_kv0 + (dspark_ ? (128ull * kMiB) : 0ull);
            size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
            cudaMemGetInfo(&f0, &t0);
            cudaSetDevice(peer_device_);
            cudaMemGetInfo(&f1, &t1);
            cudaSetDevice(device_);
            if (f0 >= need_full + pp_kv0 + kv_res0 + vision_room_ + 512ull * kMiB &&
                f1 >= need_full + post_res1 + pp_kv1 + 512ull * kMiB) {
                std::vector<void*> ptmp0, ptmp1;
                auto alloc_on = [&](int target_dev, std::vector<void*>& vec, size_t bytes) -> void* {
                    void* p = nullptr;
                    if (target_dev != device_) cudaSetDevice(target_dev);
                    const cudaError_t e = cudaMalloc(&p, bytes);
                    if (target_dev != device_) cudaSetDevice(device_);
                    if (e != cudaSuccess) return nullptr;
                    vec.push_back(p);
                    return p;
                };
                const size_t half_out_row = (size_t) (1536 / 32 * 34);
                const size_t full_out_row = half_out_row * 2;
                uint8_t* full_out_q8 = nullptr;
                uint8_t* tmp_out_half = nullptr;
                bool pp_ok = (cudaMalloc(&full_out_q8, (size_t) E * full_out_row) == cudaSuccess &&
                              cudaMalloc(&tmp_out_half, (size_t) E * half_out_row) == cudaSuccess);
                for (int l = 0; l < pack_.geo.n_layers && pp_ok; ++l) {
                    LayerWeights& w = layers_[(size_t) l];
                    LayerWeights& wp = peer_layers_[(size_t) l];
                    w.proj_fp8_full = static_cast<uint8_t*>(alloc_on(device_, ptmp0, (size_t) kProj * E));
                    w.proj_fp8_scale_full = static_cast<float*>(alloc_on(device_, ptmp0, (size_t) kProj * 4));
                    w.out_fp8_full = static_cast<uint8_t*>(alloc_on(device_, ptmp0, (size_t) E * 3072));
                    w.out_fp8_scale_full = static_cast<float*>(alloc_on(device_, ptmp0, (size_t) E * 4));
                    float* qc0 = static_cast<float*>(alloc_on(device_, ptmp0, clip_q_bytes));
                    float* rc0 = static_cast<float*>(alloc_on(device_, ptmp0, clip_r_bytes));
                    float* kc0 = static_cast<float*>(alloc_on(device_, ptmp0, conv_bytes));
                    float* vc0 = static_cast<float*>(alloc_on(device_, ptmp0, conv_bytes));
                    w.q_clip_full = qc0;
                    w.r_clip_full = rc0;
                    w.k_conv_full = kc0;
                    w.v_conv_full = vc0;

                    wp.proj_fp8_full = static_cast<uint8_t*>(alloc_on(peer_device_, ptmp1, (size_t) kProj * E));
                    wp.proj_fp8_scale_full = static_cast<float*>(alloc_on(peer_device_, ptmp1, (size_t) kProj * 4));
                    wp.out_fp8_full = static_cast<uint8_t*>(alloc_on(peer_device_, ptmp1, (size_t) E * 3072));
                    wp.out_fp8_scale_full = static_cast<float*>(alloc_on(peer_device_, ptmp1, (size_t) E * 4));
                    float* qc1 = static_cast<float*>(alloc_on(peer_device_, ptmp1, clip_q_bytes));
                    float* rc1 = static_cast<float*>(alloc_on(peer_device_, ptmp1, clip_r_bytes));
                    float* kc1 = static_cast<float*>(alloc_on(peer_device_, ptmp1, conv_bytes));
                    float* vc1 = static_cast<float*>(alloc_on(peer_device_, ptmp1, conv_bytes));
                    wp.q_clip_full = qc1;
                    wp.r_clip_full = rc1;
                    wp.k_conv_full = kc1;
                    wp.v_conv_full = vc1;

                    if (!w.proj_fp8_full || !w.proj_fp8_scale_full || !w.out_fp8_full || !w.out_fp8_scale_full || !qc0 ||
                        !rc0 || !kc0 || !vc0 || !wp.proj_fp8_full || !wp.proj_fp8_scale_full || !wp.out_fp8_full ||
                        !wp.out_fp8_scale_full || !qc1 || !rc1 || !kc1 || !vc1) {
                        pp_ok = false;
                        break;
                    }
                    cudaMemset(w.proj_fp8_full, 0, (size_t) kProj * E);
                    cudaMemset(w.proj_fp8_scale_full, 0, (size_t) kProj * 4);
                    const bool full_l = !pack_.geo.swa[(size_t) l];
                    for (const ProjPart& part : kProjParts) {
                        if (part.full_only && !full_l) continue;
                        const size_t half_rows = (size_t) (part.rows / 2);
                        const size_t half_row0 = (size_t) (part.row0 / 2);
                        if (cudaMemcpy(w.proj_fp8_full + (size_t) part.row0 * E, w.proj_fp8 + half_row0 * E,
                                       half_rows * E, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                            cudaMemcpy(w.proj_fp8_scale_full + part.row0, w.proj_fp8_scale + half_row0, half_rows * 4,
                                       cudaMemcpyDeviceToDevice) != cudaSuccess ||
                            hipMemcpyPeer(w.proj_fp8_full + ((size_t) part.row0 + half_rows) * E, device_,
                                          wp.proj_fp8 + half_row0 * E, peer_device_, half_rows * E) != hipSuccess ||
                            hipMemcpyPeer(w.proj_fp8_scale_full + part.row0 + half_rows, device_,
                                          wp.proj_fp8_scale + half_row0, peer_device_, half_rows * 4) != hipSuccess) {
                            pp_ok = false;
                            break;
                        }
                    }
                    if (!pp_ok) break;
                    if (hipMemcpyPeer(wp.proj_fp8_full, peer_device_, w.proj_fp8_full, device_, (size_t) kProj * E) !=
                            hipSuccess ||
                        hipMemcpyPeer(wp.proj_fp8_scale_full, peer_device_, w.proj_fp8_scale_full, device_,
                                      (size_t) kProj * 4) != hipSuccess) {
                        pp_ok = false;
                        break;
                    }
                    if (hipMemcpy2D(full_out_q8, full_out_row, w.out, half_out_row, half_out_row, (size_t) E,
                                    hipMemcpyDeviceToDevice) != hipSuccess ||
                        hipMemcpyPeer(tmp_out_half, device_, wp.out, peer_device_, (size_t) E * half_out_row) !=
                            hipSuccess ||
                        hipMemcpy2D(full_out_q8 + half_out_row, full_out_row, tmp_out_half, half_out_row,
                                    half_out_row, (size_t) E, hipMemcpyDeviceToDevice) != hipSuccess) {
                        pp_ok = false;
                        break;
                    }
                    prefill::q8hip::q8_0_to_fp8_rows(full_out_q8, w.out_fp8_full, w.out_fp8_scale_full, E, 3072,
                                                     nullptr);
                    if (hipMemcpyPeer(wp.out_fp8_full, peer_device_, w.out_fp8_full, device_, (size_t) E * 3072) !=
                            hipSuccess ||
                        hipMemcpyPeer(wp.out_fp8_scale_full, peer_device_, w.out_fp8_scale_full, device_,
                                      (size_t) E * 4) != hipSuccess) {
                        pp_ok = false;
                        break;
                    }
                    auto stitch_vec = [&](const float* s0, const float* s1, float* dst0, float* dst1, size_t bytes) {
                        const size_t hb = bytes / 2;
                        return cudaMemcpy(dst0, s0, hb, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                               hipMemcpyPeer(reinterpret_cast<uint8_t*>(dst0) + hb, device_, s1, peer_device_, hb) ==
                                   hipSuccess &&
                               hipMemcpyPeer(dst1, peer_device_, dst0, device_, bytes) == hipSuccess;
                    };
                    if (!stitch_vec(w.q_clip, wp.q_clip, qc0, qc1, clip_q_bytes) ||
                        !stitch_vec(w.r_clip, wp.r_clip, rc0, rc1, clip_r_bytes) ||
                        !stitch_vec(w.k_conv, wp.k_conv, kc0, kc1, conv_bytes) ||
                        !stitch_vec(w.v_conv, wp.v_conv, vc0, vc1, conv_bytes)) {
                        pp_ok = false;
                        break;
                    }
                }
                if (full_out_q8) cudaFree(full_out_q8);
                if (tmp_out_half) cudaFree(tmp_out_half);
                if (!pp_ok) {
                    (void) cudaGetLastError();
                    for (LayerWeights& w : layers_) {
                        w.proj_fp8_full = w.out_fp8_full = nullptr;
                        w.proj_fp8_scale_full = w.out_fp8_scale_full = nullptr;
                        w.q_clip_full = w.r_clip_full = w.k_conv_full = w.v_conv_full = nullptr;
                    }
                    for (LayerWeights& wp : peer_layers_) {
                        wp.proj_fp8_full = wp.out_fp8_full = nullptr;
                        wp.proj_fp8_scale_full = wp.out_fp8_scale_full = nullptr;
                        wp.q_clip_full = wp.r_clip_full = wp.k_conv_full = wp.v_conv_full = nullptr;
                    }
                    for (void* p : ptmp0) cudaFree(p);
                    if (!ptmp1.empty()) {
                        cudaSetDevice(peer_device_);
                        for (void* p : ptmp1) cudaFree(p);
                        cudaSetDevice(device_);
                    }
                } else {
                    cudaDeviceSynchronize();
                    cudaSetDevice(peer_device_);
                    cudaDeviceSynchronize();
                    cudaSetDevice(device_);
                    dev_.insert(dev_.end(), ptmp0.begin(), ptmp0.end());
                    peer_dev_.insert(peer_dev_.end(), ptmp1.begin(), ptmp1.end());
                    pp2_prefill_ready_ = true;
                    basalt::log::info("basalt inkling2",
                                      "PP2 full-width FP8 prefill shadow weights ready (%.1f MiB/card)",
                                      (double) need_full / (double) kMiB);
                }
            }
        }
    }
#endif
    {
        const uint64_t pp_headroom =
#if defined(BASALT_HIP)
            (tp2_ && pp2_prefill_ready_) ? pp2_kv_headroom_bytes(pack_.geo, ctx_, fp8_, tp2_) : 0ull;
#else
            0ull;
#endif
        for (int c = 0; c < cards(); ++c) {
            const int dev = card_device(c);
            if (dev != device_) cudaSetDevice(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            if (dev != device_) cudaSetDevice(device_);
            const uint64_t spare = kCardSpare + (c == 0 ?
#if defined(BASALT_HIP)
                vision_room_
#else
                0ull
#endif
                : 0ull) + pp_headroom;
            const uint64_t avail = (uint64_t) fb > spare ? (uint64_t) fb - spare : 0ull;
            const uint64_t cap = kv_pool_[c].taken() + avail;
            if (cap < kv_pool_[c].budget()) kv_pool_[c].set_budget(cap);
        }
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (elastic_) {   // the caches back only their base yet: the RAM experts come back while the card has room
        const uint64_t moved = promote(kCardSpare);
        basalt::log::info("basalt inkling2", "elastic spill: %lld of %lld RAM experts copied back to the card (%.2f GiB); they go back "
                          "to RAM, the least routed first, as a conversation's caches grow",
                          (long long) n_copy_, (long long) spill_.spilled, (double) moved / (double) kGiB);
    }
    return {};
}

std::string InklingModel::gpu_report(int card) const {
    if (card < 0) return {};
#if defined(BASALT_HIP)
    if (tp2_) {
        if (card == 0)
            return "tensor card 0: " + std::to_string(pack_.geo.n_layers) + " layers, head rows 0.." +
                   std::to_string(head_v0_);
        if (card == 1)
            return "tensor card 1: " + std::to_string(pack_.geo.n_layers) + " layers, head rows " +
                   std::to_string(head_v0_) + ".." + std::to_string(pack_.geo.n_vocab);
    }
#endif
    return {};
}

uint64_t InklingModel::promote(uint64_t keep_free) {
    const int ne = geo().n_expert;
    uint64_t moved = 0;
    for (const auto& [l, e] : spill_order_) {
        const size_t i = (size_t) l * ne + e;
        if (copy_[i]) continue;
        const LayerWeights& w = layers_[(size_t) l];
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (free_b < keep_free + w.expert_stride) break;
        void* p = nullptr;
        if (cudaMalloc(&p, w.expert_stride) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        const int keep = ne - w.n_spill;
        const uint8_t* src = w.spill_host + (uint64_t) (spill_.slot[(size_t) l][(size_t) e] - keep) * w.expert_stride;
        const unsigned long long at = (unsigned long long) p;
        if (cudaMemcpy(p, src, w.expert_stride, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(w.blob_table + e, &at, 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            break;
        }
        copy_[i] = p;
        ++n_copy_;
        ++layer_copies_[(size_t) l];
        moved += w.expert_stride;
    }
    return moved;
}

bool InklingModel::stage_from_card(int l, void* stream) const {
    const LayerWeights& w = layers_[(size_t) l];
    if (copy_.empty() || w.n_spill == 0 || layer_copies_[(size_t) l] < w.n_spill) return false;
    const int ne = geo().n_expert;
    for (int e = 0; e < ne; ++e)
        if (const void* c = copy_[(size_t) l * ne + e])
            cudaMemcpyAsync(w.experts + (uint64_t) spill_.slot[(size_t) l][(size_t) e] * w.expert_stride, c, w.expert_stride,
                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    return true;
}

uint64_t InklingModel::demote(uint64_t bytes, void* stream) {
    const int ne = geo().n_expert;
    std::vector<size_t> out;
    uint64_t freed = 0;
    for (auto it = spill_order_.rbegin(); it != spill_order_.rend() && freed < bytes; ++it) {
        const size_t i = (size_t) it->first * ne + it->second;
        if (!copy_[i]) continue;
        cudaMemcpyAsync(layers_[(size_t) it->first].blob_table + it->second, &host_addr_[i], 8, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        out.push_back(i);
        freed += layers_[(size_t) it->first].expert_stride;
    }
    if (out.empty()) return 0;
    cudaStreamSynchronize((cudaStream_t) stream);
    for (size_t i : out) {
        cudaFree(copy_[i]);
        copy_[i] = nullptr;
        --n_copy_;
        --layer_copies_[i / (size_t) ne];
    }
    return freed;
}

}  // namespace basalt::models::inkling2
