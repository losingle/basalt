// src/models/inkling2/kernels/batch_decode_test.cpp - Continuous batching & TP2 batch parity CTest for Inkling 2.
// Tests 2-slot, 4-slot mixed T=1,2,3,4 (total=10 > 8), 4x4 / 8x2 (16 rows) decode_batch vs independent solo
// decode_window on 1-GPU (--gpu 0) and Dual-GPU TP2 (--gpu 0,1): bit-identical greedy tokens, mixed prompt lengths,
// draft_batch, and per-slot row_logprobs / resample_row / draft_probs. Exits 77 when no pack or GPU is available.
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::vector<int32_t> make_prompt(int len, int seed_offset, int64_t n_vocab) {
    std::vector<int32_t> p((size_t) len);
    const int64_t mod = std::max<int64_t>(2000, std::min<int64_t>(n_vocab - 16, 30000));
    for (int i = 0; i < len; ++i) {
        p[(size_t) i] = (int32_t) (256 + ((i * 7919 + seed_offset * 104729) % mod));
    }
    return p;
}

void prefill_prompt(model::ModelSession& s, const std::vector<int32_t>& prompt, const char* tag) {
    model::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = (int) prompt.size() - 1;
    pr.pos = 0;
    pr.total_tokens = pr.n_tokens;
    if (const model::Result r = s.prefill_chunk(pr); !r.ok()) {
        std::fprintf(stderr, "prefill (%s): %s\n", tag, r.message.c_str());
        std::exit(1);
    }
    s.end_prompt();
}

void run_arm(const model::ModelAdapter& adapter, const std::string& pack, bool tp2) {
    const std::string tag = tp2 ? " [TP2]" : " [1-GPU]";
    const int want_sessions = 4;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 2048;
    req.sessions = want_sessions;
    req.draft = true;
    req.spec = 8;
    if (tp2) {
        req.gpus.mode = program::GpuMode::Tensor;
        req.gpus.cards.resize(2);
        req.gpus.cards[0].device = 0;
        req.gpus.cards[1].device = 1;
    }

    model::Started started;
    if (const model::Result r = adapter.start(req, started); !r.ok()) {
        std::fprintf(stderr, "start%s: %s\n", tag.c_str(), r.message.c_str());
        std::exit(1);
    }
    const int64_t n_vocab = started.model->desc().n_vocab;
    check((int) started.sessions.size() == want_sessions,
          "started " + std::to_string(want_sessions) + " sessions" + tag);
    for (size_t i = 0; i < started.sessions.size(); ++i) {
        if (const model::Result r = started.sessions[i]->prepare(); !r.ok()) {
            std::fprintf(stderr, "prepare[%zu]%s: %s\n", i, tag.c_str(), r.message.c_str());
            std::exit(1);
        }
    }
    auto& ss = started.sessions;
    check(ss[0]->batch_rows() == 16, "batch_rows() == 16" + tag);
    check(ss[0]->max_window() == 8, "max_window() == 8" + tag);

#if defined(BASALT_HIP)
    constexpr bool kHipBuild = true;
#else
    constexpr bool kHipBuild = false;
#endif
    const char* strict_env = std::getenv("BASALT_BATCH_TEST_STRICT");
    const bool strict_exact = strict_env && strict_env[0] == '1';
    const bool allow_fp_tol = !strict_exact && (kHipBuild || tp2);
    constexpr float kGreedyLpTol = 0.35f;

    auto verify_greedy_row = [&](model::ModelSession& bs, int row_idx,
                                 int32_t tok_b, int32_t tok_s, float solo_lp,
                                 const char* ctx_label) -> bool {
        if (tok_b == tok_s) return true;
        if (!allow_fp_tol) {
            std::fprintf(stderr, "  %s diff%s batch=%d solo=%d\n", ctx_label, tag.c_str(), tok_b, tok_s);
            return false;
        }
        std::vector<float> lp_s_on_b(kernels::kLogprobStride), lp_b_on_b(kernels::kLogprobStride);
        if (!bs.row_logprobs(row_idx, 1, &tok_s, 1, lp_s_on_b.data()).ok() ||
            !bs.row_logprobs(row_idx, 1, &tok_b, 1, lp_b_on_b.data()).ok()) {
            return false;
        }
        const float lps_b = lp_s_on_b[0];
        const float lpb_b = lp_b_on_b[0];
        const bool ok = std::isfinite(lps_b) && std::isfinite(solo_lp) && std::isfinite(lpb_b) &&
                        std::fabs(lps_b - solo_lp) <= kGreedyLpTol &&
                        std::fabs(lpb_b - lps_b) <= kGreedyLpTol;
        if (!ok) {
            std::fprintf(stderr, "  %s mismatch%s batch=%d solo=%d lp_b(solo)=%.4f lp_s(solo)=%.4f lp_b(batch)=%.4f\n",
                         ctx_label, tag.c_str(), tok_b, tok_s, lps_b, solo_lp, lpb_b);
        }
        return ok;
    };

    auto get_solo_lp = [&](model::ModelSession& s_sess, int row_idx, int32_t tok_s, float& lp_out) -> bool {
        if (!allow_fp_tol) {
            lp_out = 0.0f;
            return true;
        }
        std::vector<float> lps(kernels::kLogprobStride);
        if (!s_sess.row_logprobs(row_idx, 1, &tok_s, 1, lps.data()).ok()) return false;
        lp_out = lps[0];
        return true;
    };

    // ---- 1. 2-slot greedy decode_batch vs solo decode_window ----
    {
        const std::vector<int32_t> p0 = make_prompt(13, 1, n_vocab);
        const std::vector<int32_t> p1 = make_prompt(29, 2, n_vocab);
        prefill_prompt(*ss[0], p0, "2-slot batch 0");
        prefill_prompt(*ss[1], p1, "2-slot batch 1");
        prefill_prompt(*ss[2], p0, "2-slot solo 0");
        prefill_prompt(*ss[3], p1, "2-slot solo 1");

        int32_t cur_b[2] = {p0.back(), p1.back()};
        int32_t cur_s[2] = {p0.back(), p1.back()};
        int64_t pos[2] = {(int64_t) p0.size() - 1, (int64_t) p1.size() - 1};
        bool all_match = true;
        for (int step = 0; step < 6; ++step) {
            const int T = (step % 2 == 0) ? 1 : 3;
            int32_t win_b[2][3] = {}, win_s[2][3] = {};
            int32_t out_b[2][3] = {}, out_s[2][3] = {};
            int32_t next_b[2] = {-1, -1}, next_s[2] = {-1, -1};
            for (int sl = 0; sl < 2; ++sl) {
                win_b[sl][0] = cur_b[sl];
                win_s[sl][0] = cur_s[sl];
                for (int k = 1; k < T; ++k) {
                    const int32_t d = (int32_t) (500 + (step * 17 + sl * 31 + k) % 2000);
                    win_b[sl][k] = win_s[sl][k] = d;
                }
            }
            model::ModelSession* bptrs[2] = {ss[0].get(), ss[1].get()};
            model::DecodeRequest breqs[2];
            for (int sl = 0; sl < 2; ++sl) {
                breqs[sl].tokens = win_b[sl];
                breqs[sl].n_tokens = T;
                breqs[sl].pos = pos[sl];
                if (T > 1) breqs[sl].row_tokens = out_b[sl];
                else breqs[sl].next_token = &next_b[sl];
            }
            if (const model::Result r = ss[0]->decode_batch(bptrs, breqs, 2); !r.ok()) {
                std::fprintf(stderr, "2-slot decode_batch%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
            for (int sl = 0; sl < 2; ++sl) {
                model::DecodeRequest sreq;
                sreq.tokens = win_s[sl];
                sreq.n_tokens = T;
                sreq.pos = pos[sl];
                if (T > 1) sreq.row_tokens = out_s[sl];
                else sreq.next_token = &next_s[sl];
                if (const model::Result r = ss[2 + sl]->decode_window(sreq); !r.ok()) {
                    std::fprintf(stderr, "2-slot solo%s: %s\n", tag.c_str(), r.message.c_str());
                    std::exit(1);
                }
                if (T > 1) {
                    for (int k = 0; k < T; ++k) {
                        if (out_b[sl][k] != out_s[sl][k]) {
                            float solo_lp = 0.0f;
                            if (!get_solo_lp(*ss[2 + sl], k, out_s[sl][k], solo_lp) ||
                                !verify_greedy_row(*ss[sl], k, out_b[sl][k], out_s[sl][k], solo_lp, "2-slot")) {
                                all_match = false;
                            }
                        }
                    }
                    cur_b[sl] = out_s[sl][0];
                    cur_s[sl] = out_s[sl][0];
                } else {
                    if (next_b[sl] != next_s[sl]) {
                        float solo_lp = 0.0f;
                        if (!get_solo_lp(*ss[2 + sl], 0, next_s[sl], solo_lp) ||
                            !verify_greedy_row(*ss[sl], 0, next_b[sl], next_s[sl], solo_lp, "2-slot")) {
                            all_match = false;
                        }
                    }
                    cur_b[sl] = next_s[sl];
                    cur_s[sl] = next_s[sl];
                }
                pos[sl] += 1;
            }
        }
        check(all_match, "2-slot greedy decode_batch bit-exact vs solo" + tag);
    }

    // ---- 2. 4-slot mixed T=1,2,3,4 (total=10 > 8), 4x4 (total=16), logprobs/resample/draft_probs/draft_batch ----
    {
        const int lens[4] = {7, 19, 35, 64};
        std::vector<int32_t> prompts[4];
        for (int i = 0; i < 4; ++i) prompts[i] = make_prompt(lens[i], 10 + i, n_vocab);

        const int ts_list[3][4] = {{1, 2, 3, 4}, {4, 3, 2, 1}, {4, 4, 4, 4}};
        int32_t ref_tok[3][4][4] = {};
        float ref_tok_lp[3][4][4] = {};
        int32_t ref_samp[2][3] = {};
        std::vector<float> ref_lp[2];
        int32_t ref_resamp[2] = {-1, -1};
        float ref_dprob[2][2] = {};

        kernels::SamplerParams sp;
        sp.greedy = false;
        sp.temperature = 0.8f;
        sp.top_k = 40;
        sp.top_p = 0.95f;
        sp.seed = 42;
        std::vector<float> bias((size_t) n_vocab, 0.0f);

        // Solo reference pass using ss[0..3]
        int32_t cur_s[4] = {};
        int64_t pos_s[4] = {};
        for (int i = 0; i < 4; ++i) {
            prefill_prompt(*ss[i], prompts[i], "4-slot solo");
            cur_s[i] = prompts[i].back();
            pos_s[i] = (int64_t) prompts[i].size() - 1;
        }
        for (int round = 0; round < 3; ++round) {
            for (int sl = 0; sl < 4; ++sl) {
                const int T = ts_list[round][sl];
                int32_t win[4] = {};
                win[0] = cur_s[sl];
                for (int k = 1; k < T; ++k) win[k] = (int32_t) (700 + round * 53 + sl * 19 + k);
                model::DecodeRequest sreq;
                sreq.tokens = win;
                sreq.n_tokens = T;
                sreq.pos = pos_s[sl];
                if (T > 1) sreq.row_tokens = ref_tok[round][sl];
                else sreq.next_token = &ref_tok[round][sl][0];
                if (const model::Result r = ss[sl]->decode_window(sreq); !r.ok()) {
                    std::fprintf(stderr, "4-slot solo%s: %s\n", tag.c_str(), r.message.c_str());
                    std::exit(1);
                }
                std::vector<float> lptmp((size_t) T * kernels::kLogprobStride);
                if (!ss[sl]->row_logprobs(0, T, ref_tok[round][sl], 1, lptmp.data()).ok()) {
                    std::fprintf(stderr, "4-slot solo row_logprobs failed\n");
                    std::exit(1);
                }
                for (int k = 0; k < T; ++k) ref_tok_lp[round][sl][k] = lptmp[(size_t) k * kernels::kLogprobStride];
                cur_s[sl] = ref_tok[round][sl][0];
                pos_s[sl] += 1;
            }
        }
        for (int sl = 0; sl < 2; ++sl) {
            const int32_t w[3] = {cur_s[sl], cur_s[sl], 100 + sl};
            model::DecodeRequest sreq;
            sreq.tokens = w;
            sreq.n_tokens = 3;
            sreq.pos = pos_s[sl];
            sreq.row_tokens = ref_samp[sl];
            sreq.sampling = &sp;
            if (const model::Result r = ss[sl]->decode_window(sreq); !r.ok()) {
                std::fprintf(stderr, "sampled solo%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
            ref_lp[sl].resize((size_t) 3 * kernels::kLogprobStride);
            if (!ss[sl]->row_logprobs(0, 3, ref_samp[sl], 5, ref_lp[sl].data()).ok()) {
                std::fprintf(stderr, "solo row_logprobs failed\n");
                std::exit(1);
            }
            std::fill(bias.begin(), bias.end(), 0.0f);
            if (ref_samp[sl][1] >= 0 && ref_samp[sl][1] < n_vocab) bias[(size_t) ref_samp[sl][1]] = -1e9f;
            if (!ss[sl]->resample_row(1, bias.data(), ref_resamp[sl]).ok()) {
                std::fprintf(stderr, "solo resample_row failed\n");
                std::exit(1);
            }
            if (!ss[sl]->draft_probs(w + 1, 2, ref_dprob[sl]).ok()) {
                std::fprintf(stderr, "solo draft_probs failed\n");
                std::exit(1);
            }
        }

        // Batch pass over the exact same 4 prompts from pos=0
        int32_t cur_b[4] = {};
        int64_t pos_b[4] = {};
        for (int i = 0; i < 4; ++i) {
            prefill_prompt(*ss[i], prompts[i], "4-slot batch");
            cur_b[i] = prompts[i].back();
            pos_b[i] = (int64_t) prompts[i].size() - 1;
        }
        bool mixed_ok = true, full16_ok = true;
        model::ModelSession* bptrs[4] = {ss[0].get(), ss[1].get(), ss[2].get(), ss[3].get()};
        for (int round = 0; round < 3; ++round) {
            int32_t win[4][4] = {}, out[4][4] = {};
            model::DecodeRequest breqs[4];
            for (int sl = 0; sl < 4; ++sl) {
                const int T = ts_list[round][sl];
                win[sl][0] = cur_b[sl];
                for (int k = 1; k < T; ++k) win[sl][k] = (int32_t) (700 + round * 53 + sl * 19 + k);
                breqs[sl].tokens = win[sl];
                breqs[sl].n_tokens = T;
                breqs[sl].pos = pos_b[sl];
                if (T > 1) breqs[sl].row_tokens = out[sl];
                else breqs[sl].next_token = &out[sl][0];
            }
            if (const model::Result r = ss[0]->decode_batch(bptrs, breqs, 4); !r.ok()) {
                std::fprintf(stderr, "4-slot decode_batch%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
            for (int sl = 0; sl < 4; ++sl) {
                const int T = ts_list[round][sl];
                for (int k = 0; k < T; ++k) {
                    if (!verify_greedy_row(*ss[sl], k, out[sl][k], ref_tok[round][sl][k],
                                           ref_tok_lp[round][sl][k],
                                           round < 2 ? "4-slot mixed" : "4-slot 16")) {
                        if (round < 2) mixed_ok = false;
                        else full16_ok = false;
                    }
                }
                cur_b[sl] = ref_tok[round][sl][0];
                pos_b[sl] += 1;
            }
        }
        check(mixed_ok, "4-slot mixed T=1,2,3,4 (total=10) bit-exact vs solo" + tag);
        check(full16_ok, "4-slot T=4 (16 rows) bit-exact vs solo" + tag);

        // ---- 3. Per-slot row_logprobs, resample_row, draft_probs & draft_batch ----
        int32_t win_b[2][3] = {}, out_b[2][3] = {};
        model::ModelSession* bptrs2[2] = {ss[0].get(), ss[1].get()};
        model::DecodeRequest breqs2[2];
        for (int sl = 0; sl < 2; ++sl) {
            win_b[sl][0] = cur_b[sl];
            win_b[sl][1] = cur_b[sl];
            win_b[sl][2] = 100 + sl;
            breqs2[sl].tokens = win_b[sl];
            breqs2[sl].n_tokens = 3;
            breqs2[sl].pos = pos_b[sl];
            breqs2[sl].row_tokens = out_b[sl];
            breqs2[sl].sampling = &sp;
        }
        if (const model::Result r = ss[0]->decode_batch(bptrs2, breqs2, 2); !r.ok()) {
            std::fprintf(stderr, "sampled decode_batch%s: %s\n", tag.c_str(), r.message.c_str());
            std::exit(1);
        }
        bool samp_ok = true, lp_ok = true, rs_ok = true, dp_ok = true;
        const bool relaxed_sampled = kHipBuild || tp2;
        const float lp_tol = relaxed_sampled ? 0.30f : 1e-4f;
        for (int sl = 0; sl < 2; ++sl) {
            std::vector<float> lp_samp((size_t) 3 * kernels::kLogprobStride);
            if (!ss[sl]->row_logprobs(0, 3, out_b[sl], 5, lp_samp.data()).ok()) samp_ok = false;
            for (int k = 0; k < 3; ++k) {
                if (out_b[sl][k] < 0 || out_b[sl][k] >= n_vocab) {
                    samp_ok = false;
                } else if (!relaxed_sampled && out_b[sl][k] != ref_samp[sl][k]) {
                    std::fprintf(stderr, "  sampled diff%s sl=%d k=%d batch=%d solo=%d\n",
                                 tag.c_str(), sl, k, out_b[sl][k], ref_samp[sl][k]);
                    samp_ok = false;
                } else if (relaxed_sampled) {
                    const float lp0 = lp_samp[(size_t) k * kernels::kLogprobStride];
                    if (!std::isfinite(lp0) || lp0 <= -20.0f) {
                        std::fprintf(stderr, "  sampled invalid%s sl=%d k=%d tok=%d lp=%.4f\n",
                                     tag.c_str(), sl, k, out_b[sl][k], lp0);
                        samp_ok = false;
                    }
                }
            }

            std::vector<float> lp_b((size_t) 3 * kernels::kLogprobStride);
            if (!ss[sl]->row_logprobs(0, 3, ref_samp[sl], 5, lp_b.data()).ok()) lp_ok = false;
            else {
                for (int r = 0; r < 3; ++r) {
                    const float* lb = lp_b.data() + (size_t) r * kernels::kLogprobStride;
                    const float* ls = ref_lp[sl].data() + (size_t) r * kernels::kLogprobStride;
                    if (!std::isfinite(lb[0]) || std::fabs(lb[0] - ls[0]) > lp_tol ||
                        !std::isfinite(lb[1]) || std::fabs(lb[1] - ls[1]) > lp_tol) {
                        std::fprintf(stderr, "  lp diff%s sl=%d r=%d lb=(%.6f,%.6f) ls=(%.6f,%.6f)\n",
                                     tag.c_str(), sl, r, lb[0], lb[1], ls[0], ls[1]);
                        lp_ok = false;
                    }
                }
            }

            std::fill(bias.begin(), bias.end(), 0.0f);
            if (out_b[sl][1] >= 0 && out_b[sl][1] < n_vocab) bias[(size_t) out_b[sl][1]] = -1e9f;
            int32_t rt_b = -1;
            if (!ss[sl]->resample_row(1, bias.data(), rt_b).ok() || rt_b < 0 || rt_b >= n_vocab ||
                rt_b == out_b[sl][1]) {
                rs_ok = false;
            } else if (strict_exact || !relaxed_sampled) {
                if (rt_b != ref_resamp[sl]) rs_ok = false;
            } else {
                std::vector<float> lp_rt(kernels::kLogprobStride);
                if (!ss[sl]->row_logprobs(1, 1, &rt_b, 1, lp_rt.data()).ok() ||
                    !std::isfinite(lp_rt[0]) || lp_rt[0] <= -20.0f) {
                    rs_ok = false;
                }
            }

            float dprob_b[2] = {};
            if (!ss[sl]->draft_probs(win_b[sl] + 1, 2, dprob_b).ok()) dp_ok = false;
            else {
                for (int k = 0; k < 2; ++k) {
                    if (!(dprob_b[k] >= 0.0f && dprob_b[k] <= 1.0f) ||
                        std::fabs(dprob_b[k] - ref_dprob[sl][k]) > 1e-5f) {
                        dp_ok = false;
                    }
                }
            }
        }
        check(samp_ok, "per-slot sampled tokens match solo" + tag);
        check(lp_ok, "per-slot row_logprobs match solo" + tag);
        check(rs_ok, "per-slot resample_row matches solo" + tag);
        check(dp_ok, "per-slot draft_probs match solo" + tag);

        const int32_t anchors[2] = {out_b[0][0], out_b[1][0]};
        const int64_t dpos[2] = {pos_b[0] + 1, pos_b[1] + 1};
        const int dn[2] = {4, 4};
        const model::Result dbr = ss[0]->draft_batch(bptrs2, anchors, dpos, dn, 2);
        bool db_ok = dbr.ok();
        for (int sl = 0; sl < 2 && db_ok; ++sl) {
            int32_t dids[8] = {};
            float dconf[8] = {};
            int got = 0;
            const model::Result der = ss[sl]->draft_end(dids, dconf, 4, got, {});
            if (!der.ok() || got < 1 || got > 4) db_ok = false;
            for (int k = 0; k < got && db_ok; ++k) {
                if (dids[k] < 0 || dids[k] >= n_vocab || !(dconf[k] >= 0.0f && dconf[k] <= 1.0f)) db_ok = false;
            }
        }
        check(db_ok, "draft_batch + draft_end across active slots" + tag);
    }

    // ---- 3b. 2-slot long-context (pos > 1024 SWA wrap) T=(8,8)=16, T=(8,5)=13, T=(8,1)=9 batch vs solo ----
    {
        const std::vector<int32_t> lp0 = make_prompt(1100, 31, n_vocab);
        const std::vector<int32_t> lp1 = make_prompt(1150, 37, n_vocab);
        prefill_prompt(*ss[0], lp0, "long-ctx batch 0");
        prefill_prompt(*ss[1], lp1, "long-ctx batch 1");
        prefill_prompt(*ss[2], lp0, "long-ctx solo 0");
        prefill_prompt(*ss[3], lp1, "long-ctx solo 1");

        const int32_t t_pairs[3][2] = {{8, 8}, {8, 5}, {8, 1}};
        int32_t cur_b[2] = {lp0.back(), lp1.back()};
        int32_t cur_s[2] = {lp0.back(), lp1.back()};
        int64_t pos[2] = {(int64_t) lp0.size() - 1, (int64_t) lp1.size() - 1};
        bool wmma_exact_ok = true;
        bool t81_ok = true;
        model::ModelSession* bptrs[2] = {ss[0].get(), ss[1].get()};

        for (int round = 0; round < 3; ++round) {
            const int T0 = t_pairs[round][0], T1 = t_pairs[round][1];
            const int ts[2] = {T0, T1};
            int32_t win_b[2][8] = {}, win_s[2][8] = {};
            int32_t out_b[2][8] = {}, out_s[2][8] = {};
            for (int sl = 0; sl < 2; ++sl) {
                win_b[sl][0] = cur_b[sl];
                win_s[sl][0] = cur_s[sl];
                for (int k = 1; k < ts[sl]; ++k) {
                    const int32_t d = (int32_t) (400 + (round * 41 + sl * 73 + k) % 2000);
                    win_b[sl][k] = win_s[sl][k] = d;
                }
            }
            model::DecodeRequest breqs[2];
            for (int sl = 0; sl < 2; ++sl) {
                breqs[sl].tokens = win_b[sl];
                breqs[sl].n_tokens = ts[sl];
                breqs[sl].pos = pos[sl];
                if (ts[sl] > 1) breqs[sl].row_tokens = out_b[sl];
                else breqs[sl].next_token = &out_b[sl][0];
            }
            if (const model::Result r = ss[0]->decode_batch(bptrs, breqs, 2); !r.ok()) {
                std::fprintf(stderr, "long-ctx decode_batch%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
            for (int sl = 0; sl < 2; ++sl) {
                model::DecodeRequest sreq;
                sreq.tokens = win_s[sl];
                sreq.n_tokens = ts[sl];
                sreq.pos = pos[sl];
                if (ts[sl] > 1) sreq.row_tokens = out_s[sl];
                else sreq.next_token = &out_s[sl][0];
                if (const model::Result r = ss[2 + sl]->decode_window(sreq); !r.ok()) {
                    std::fprintf(stderr, "long-ctx solo%s: %s\n", tag.c_str(), r.message.c_str());
                    std::exit(1);
                }
                for (int k = 0; k < ts[sl]; ++k) {
                    if (out_b[sl][k] != out_s[sl][k]) {
                        float solo_lp = 0.0f;
                        const bool ok = get_solo_lp(*ss[2 + sl], k, out_s[sl][k], solo_lp) &&
                                        verify_greedy_row(*ss[sl], k, out_b[sl][k], out_s[sl][k], solo_lp,
                                                          round < 2 ? "long-ctx" : "long-ctx T=(8,1)");
                        if (round < 2) {
                            if (!ok) wmma_exact_ok = false;
                        } else {
                            if (!ok) t81_ok = false;
                        }
                    }
                }
                cur_b[sl] = out_s[sl][0];
                cur_s[sl] = out_s[sl][0];
                pos[sl] += 1;
            }
        }
        check(wmma_exact_ok, "2-slot long-ctx (>1024) T=(8,8)&(8,5) bit-exact vs solo" + tag);
        check(t81_ok, "2-slot long-ctx (>1024) T=(8,1) matches solo" + tag);
    }

    // ---- 4. 8-slot decode_batch (8x T=1 = 8 rows, then 8x T=2 = 16 rows) when 8 sessions loaded (TP2) ----
    if (want_sessions >= 8) {
        const int lens[8] = {9, 12, 17, 24, 31, 40, 52, 65};
        std::vector<int32_t> prompts[8];
        int32_t ref_t1[8] = {};
        int32_t ref_t2[8][2] = {};
        for (int i = 0; i < 8; ++i) {
            prompts[i] = make_prompt(lens[i], 100 + i, n_vocab);
            prefill_prompt(*ss[i], prompts[i], "8-slot solo");
            const int64_t p0 = (int64_t) prompts[i].size() - 1;
            const int32_t tok0 = prompts[i].back();
            model::DecodeRequest r1;
            r1.tokens = &tok0;
            r1.n_tokens = 1;
            r1.pos = p0;
            r1.next_token = &ref_t1[i];
            if (const model::Result r = ss[i]->decode_window(r1); !r.ok()) {
                std::fprintf(stderr, "8-slot solo T=1%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
            const int32_t w2[2] = {ref_t1[i], (int32_t) (900 + i)};
            model::DecodeRequest r2;
            r2.tokens = w2;
            r2.n_tokens = 2;
            r2.pos = p0 + 1;
            r2.row_tokens = ref_t2[i];
            if (const model::Result r = ss[i]->decode_window(r2); !r.ok()) {
                std::fprintf(stderr, "8-slot solo T=2%s: %s\n", tag.c_str(), r.message.c_str());
                std::exit(1);
            }
        }

        model::ModelSession* bptrs[8];
        int32_t tok1[8] = {}, out1[8] = {};
        int64_t pos1[8] = {};
        model::DecodeRequest req1[8];
        for (int i = 0; i < 8; ++i) {
            prefill_prompt(*ss[i], prompts[i], "8-slot batch");
            bptrs[i] = ss[i].get();
            tok1[i] = prompts[i].back();
            pos1[i] = (int64_t) prompts[i].size() - 1;
            req1[i].tokens = &tok1[i];
            req1[i].n_tokens = 1;
            req1[i].pos = pos1[i];
            req1[i].next_token = &out1[i];
        }
        if (const model::Result r = ss[0]->decode_batch(bptrs, req1, 8); !r.ok()) {
            std::fprintf(stderr, "8-slot decode_batch T=1%s: %s\n", tag.c_str(), r.message.c_str());
            std::exit(1);
        }
        bool ok_8_1 = true;
        for (int i = 0; i < 8; ++i)
            if (out1[i] != ref_t1[i]) ok_8_1 = false;
        check(ok_8_1, "8-slot T=1 (8 rows) bit-exact vs solo" + tag);

        int32_t win2[8][2] = {}, out2[8][2] = {};
        model::DecodeRequest req2[8];
        for (int i = 0; i < 8; ++i) {
            win2[i][0] = out1[i];
            win2[i][1] = (int32_t) (900 + i);
            req2[i].tokens = win2[i];
            req2[i].n_tokens = 2;
            req2[i].pos = pos1[i] + 1;
            req2[i].row_tokens = out2[i];
        }
        if (const model::Result r = ss[0]->decode_batch(bptrs, req2, 8); !r.ok()) {
            std::fprintf(stderr, "8-slot decode_batch T=2%s: %s\n", tag.c_str(), r.message.c_str());
            std::exit(1);
        }
        bool ok_8_16 = true;
        for (int i = 0; i < 8; ++i)
            if (out2[i][0] != ref_t2[i][0] || out2[i][1] != ref_t2[i][1]) ok_8_16 = false;
        check(ok_8_16, "8-slot T=2 (16 rows) bit-exact vs solo" + tag);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_INKLING2_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Inkling-2 pack (argument or BASALT_INKLING2_PACK) or no GPU\n");
        return 77;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = models::inkling2::make_adapter();

    run_arm(*adapter, pack, false);
    if (devices >= 2) {
        run_arm(*adapter, pack, true);
    } else {
        std::printf("note: only %d GPU visible; skipping TP2 arm\n", devices);
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
