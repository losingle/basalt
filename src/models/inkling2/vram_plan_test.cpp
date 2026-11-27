// src/models/inkling2/vram_plan_test.cpp - CPU verification of multi-slot VRAM accounting (pro/flash/max).
#include "models/inkling2/model.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using basalt::models::inkling2::Geometry;
using basalt::models::inkling2::Pack;
using basalt::models::inkling2::Visit;
using basalt::models::inkling2::post_attach_reserve_bytes;
using basalt::models::inkling2::pp2_kv_headroom_bytes;
using basalt::models::inkling2::session_shared_bytes;
using basalt::models::inkling2::session_slot_bytes;
using basalt::models::inkling2::session_total_bytes;

constexpr uint64_t kMiB = 1ull << 20;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

Pack make_inkling2_pack() {
    Pack p;
    Geometry& g = p.geo;
    g.n_layers = 24;
    g.n_embd = 2304;
    g.n_expert = 128;
    g.n_used = 4;
    g.n_ff_exp = 768;
    g.window = 1024;
    g.gate_rank = 256;
    g.loop_start = 6;
    g.loop_end = 18;
    g.swa.assign((size_t) g.n_layers, true);
    // 8 global visits + 36 swa visits = 44 total visits matching Inkling 2 mini.
    for (int l : {5, 11, 17, 23}) g.swa[(size_t) l] = false;
    g.visits.clear();
    for (int i = 0; i < 44; ++i) g.visits.push_back(Visit{i < 8 ? 5 : 0, 0, i});
    p.dflash2.present = true;
    p.dflash2.n_layers = 5;
    p.dflash2.window = 1024;
    return p;
}

}  // namespace

int main() {
    const Pack p = make_inkling2_pack();
    const Geometry& g = p.geo;

    // Dual R9700 card budget after base dense+head+dflash2 weights (~1.89 GiB) on 32,624 MiB VRAM.
    constexpr uint64_t kFreeAfterDense0 = 30738ull * kMiB;
    constexpr uint64_t kFreeAfterDense1 = 31024ull * kMiB;
    constexpr uint64_t kExpertsFullCard = 15063ull * kMiB;   // 128/card replicated-balanced
    constexpr uint64_t kSpare = 1024ull * kMiB;
    constexpr uint64_t kRepMargin = 2048ull * kMiB;
    constexpr uint64_t kDenseFp8Shadow = 1049ull * kMiB;
    constexpr uint64_t kPp2FullWeights = 621ull * kMiB;

    // 1. inkling-2-mini-flash (parallel=6, max-context=393216 -> 65536/slot, kv=fp8)
    {
        constexpr int64_t kCtx = 65536;
        constexpr size_t kSess = 6;
        const uint64_t sh0 = session_shared_bytes(g, p, true, true, true, 0);
        const uint64_t sh1 = session_shared_bytes(g, p, true, true, true, 1);
        const uint64_t sl0 = session_slot_bytes(g, p, kCtx, true, true, true, 0);
        const uint64_t sl1 = session_slot_bytes(g, p, kCtx, true, true, true, 1);
        const uint64_t tot0 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 0);
        const uint64_t tot1 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 1);
        const uint64_t post0 = post_attach_reserve_bytes(p, kCtx, true, true, true, kSess, 0);
        const uint64_t post1 = post_attach_reserve_bytes(p, kCtx, true, true, true, kSess, 1);
        const uint64_t pp_kv = pp2_kv_headroom_bytes(g, kCtx, true, true);

        std::printf("flash: sh0=%.1f sh1=%.1f sl0=%.1f sl1=%.1f tot0=%.1f tot1=%.1f pp_kv=%.1f MiB\n",
                    (double) sh0 / kMiB, (double) sh1 / kMiB, (double) sl0 / kMiB, (double) sl1 / kMiB,
                    (double) tot0 / kMiB, (double) tot1 / kMiB, (double) pp_kv / kMiB);

        check(tot0 == sh0 + kSess * sl0, "flash total0 matches shared + 6 * slot0");
        check(tot0 < 7600ull * kMiB && tot1 < 6600ull * kMiB, "flash multi-slot reservation stays ~7.0 / ~6.0 GiB");
        check(kExpertsFullCard + tot0 + kSpare + kRepMargin <= kFreeAfterDense0,
              "flash fits replicated-balanced 128/card on GPU0");
        check(kExpertsFullCard + tot1 + kSpare + kRepMargin <= kFreeAfterDense1,
              "flash fits replicated-balanced 128/card on GPU1");
        const uint64_t f0_before_pp2 = kFreeAfterDense0 - kExpertsFullCard - tot0 - kDenseFp8Shadow;
        const uint64_t f1_before_pp2 = kFreeAfterDense1 - kExpertsFullCard - tot1 - kDenseFp8Shadow;
        check(f0_before_pp2 >= kPp2FullWeights + post0 + pp_kv + 1536ull * kMiB,
              "flash fits PP2 full-width FP8 prefill on GPU0");
        check(f1_before_pp2 >= kPp2FullWeights + post1 + pp_kv + 1536ull * kMiB,
              "flash fits PP2 full-width FP8 prefill on GPU1");
        check(post1 < 256ull * kMiB, "flash DFlash2 post_attach_reserve does not over-reserve DSpark peer KV");
    }

    // 2. inkling-2-mini-pro (parallel=2, max-context=262144 -> 131072/slot, kv=fp8)
    {
        constexpr int64_t kCtx = 131072;
        constexpr size_t kSess = 2;
        const uint64_t tot0 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 0);
        const uint64_t tot1 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 1);
        const uint64_t post0 = post_attach_reserve_bytes(p, kCtx, true, true, true, kSess, 0);
        const uint64_t pp_kv = pp2_kv_headroom_bytes(g, kCtx, true, true);
        std::printf("pro:   tot0=%.1f tot1=%.1f pp_kv=%.1f MiB\n", (double) tot0 / kMiB, (double) tot1 / kMiB,
                    (double) pp_kv / kMiB);
        check(kExpertsFullCard + tot0 + kSpare + kRepMargin <= kFreeAfterDense0,
              "pro fits replicated-balanced 128/card on GPU0");
        check(kExpertsFullCard + tot1 + kSpare + kRepMargin <= kFreeAfterDense1,
              "pro fits replicated-balanced 128/card on GPU1");
        const uint64_t f0_before_pp2 = kFreeAfterDense0 - kExpertsFullCard - tot0 - kDenseFp8Shadow;
        check(f0_before_pp2 >= kPp2FullWeights + post0 + pp_kv + 1536ull * kMiB,
              "pro fits PP2 full-width FP8 prefill on GPU0");
    }

    // 3. inkling-2-mini-max (parallel=1, max-context=1048576 -> 1048576/slot, kv=fp8)
    {
        constexpr int64_t kCtx = 1048576;
        constexpr size_t kSess = 1;
        const uint64_t tot0 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 0);
        const uint64_t tot1 = session_total_bytes(g, p, kCtx, true, true, true, kSess, 1);
        const uint64_t post0 = post_attach_reserve_bytes(p, kCtx, true, true, true, kSess, 0);
        const uint64_t pp_kv = pp2_kv_headroom_bytes(g, kCtx, true, true);
        std::printf("max:   tot0=%.1f tot1=%.1f pp_kv=%.1f MiB\n", (double) tot0 / kMiB, (double) tot1 / kMiB,
                    (double) pp_kv / kMiB);
        check(kExpertsFullCard + tot0 + kSpare + kRepMargin <= kFreeAfterDense0,
              "max fits replicated-balanced 128/card on GPU0");
        check(kExpertsFullCard + tot1 + kSpare + kRepMargin <= kFreeAfterDense1,
              "max fits replicated-balanced 128/card on GPU1");
        const uint64_t f0_before_pp2 = kFreeAfterDense0 - kExpertsFullCard - tot0 - kDenseFp8Shadow;
        check(f0_before_pp2 < kPp2FullWeights + post0 + pp_kv + 1536ull * kMiB,
              "max cleanly skips PP2 full-width weight allocation when split-KV shadows exceed VRAM");
    }

    // 4. inkling-2-mini-uncensored (parallel=2, slot-full-context ctx=262144, kv=fp16, legacy DSpark)
    {
        Pack p_ds = p;
        p_ds.dflash2.present = false;
        constexpr int64_t kCtx = 262144;
        constexpr size_t kSess = 2;
        constexpr uint64_t kVisionRoom = 1372ull * kMiB;
        // Observed GPU0 free VRAM on dual-R9700 right after Q8-MoE/decode/head/router shadows
        // and before PP2 full-width weight allocation (2834 MiB free after PP2 + 621 MiB PP2 weights).
        constexpr uint64_t kUncensoredFreeAfterOtherShadows = 3455ull * kMiB;
        const uint64_t tot0 = session_total_bytes(g, p_ds, kCtx, false, true, true, kSess, 0);
        const uint64_t pp_kv0 = pp2_kv_headroom_bytes(g, kCtx, false, true);
        std::printf("uncen: tot0=%.1f pp_kv0=%.1f MiB\n", (double) tot0 / kMiB, (double) pp_kv0 / kMiB);
        check(pp_kv0 >= 2048ull * kMiB && pp_kv0 <= 2150ull * kMiB,
              "uncensored FP16 split-KV shadow estimate matches runtime (~2094 MiB)");
        check(kUncensoredFreeAfterOtherShadows < kPp2FullWeights + pp_kv0 + kVisionRoom + 512ull * kMiB,
              "uncensored cleanly skips PP2 full-width weight allocation after Q8-MoE/decode shadows");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
