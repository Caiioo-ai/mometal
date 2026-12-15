// Phase 0 Pure-C++20 Invariant Suite:
//  1. ABI & global Function Constant registry checks (no collisions, exact sizes)
//  2. Exact analytical probability-tree integration on production mi::Sampler OT couplings
//     (Leviathan, Kantorovich negative coupling, CanOT-2 induced marginal, Philox-53 bounds,
//      reversible penalty symmetry, and NaN/Inf sanitization)
//  3. Mach VM telemetry sanity check (phys_footprint, available_ram, total_ram)

#include "ane_policy.hpp"
#include "attn_params.hpp"
#include "memory_governor.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "spec_engine.hpp"
#include "spec_runner.hpp"

#include <fstream>
#include <sstream>
#include "state_bank.hpp"
#include "state_io.hpp"
#include "tokenizer.hpp"
#include "vm_stats.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <set>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, double metric = 0.0) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (metric=%.3e)\n", name, metric);
    }
}

mi::DraftDist make_draft(const std::vector<std::pair<int, float>>& supp) {
    mi::DraftDist q{};
    double sum = 0.0;
    for (auto [id, w] : supp) sum += static_cast<double>(w);
    q.count = static_cast<uint32_t>(supp.size());
    float best = 0.0f;
    for (size_t i = 0; i < supp.size(); ++i) {
        const float p = static_cast<float>(static_cast<double>(supp[i].second) / sum);
        q.cands[i] = mi::LogitCand{p, static_cast<uint32_t>(supp[i].first)};
        if (p > best) best = p;
    }
    q.sampled_id = static_cast<uint32_t>(supp[0].first);
    q.sampled_q = q.cands[0].val;
    q.q_top1 = best;
    return q;
}

void test_fc_registry_unique() {
    using namespace mi::fc;
    const uint32_t ids[] = {
        FC_QUANT_SCHEME, FC_ALIGNED16, FC_EPILOGUE, FC_ADD_RESIDUAL, FC_OUT_F16,
        FC_ACT_F16, FC_HAS_BIAS, FC_NORM_PLUS_ONE,
        FC_DIM_D, FC_DIM_N, FC_DIM_K, FC_DIM_INTER, FC_DIM_SHARED_INTER, FC_DIM_VOCAB,
        FC_NUM_EXPERTS, FC_TOP_K, FC_NUM_Q_HEADS, FC_NUM_KV_HEADS, FC_HEAD_DIM, FC_ROTARY_DIM,
        FC_ATTN_HEAD_DIM, FC_ATTN_GQA, FC_KV_BITS, FC_KV_PAGED, FC_SPARSE_MODE,
        FC_GATE_SIGMOID, FC_REL_BASIS_SINK, FC_M_ROPE, FC_BKEYS_F16, FC_MASK_MODE,
        FC_GDN_STATE_BF16, FC_GDN_HK, FC_GDN_HV, FC_HC_BRANCHES, FC_MOE_ROUTER_Q8,
        FC_MOE_HAS_SHARED, FC_LOOP_PASSES, FC_CONV_WIDTH,
        FC_HAS_PENALTIES, FC_SKIP_LOGITS, FC_HAS_LOGIT_MASK, FC_ANE_GROUP_ROWS,
        FC_ANE_IS_LUT4, FC_BITSCREEN_B,
        FC_SPLIT_K, FC_RING_WINDOW, FC_DF_TARGETS,
        FC_SEG_N0, FC_SEG_N1, FC_SEG_N2, FC_SEG_N3, FC_IDX_HEADS, FC_IDX_COMPRESS, FC_MAX_ID
    };
    std::set<uint32_t> seen;
    bool ok = true;
    for (uint32_t id : ids) {
        if (id > FC_MAX_ID || !seen.insert(id).second) ok = false;
    }
    check(ok && seen.size() == 54u, "fc_registry_global_54_unique");
    // Ensure compatibility with unified_attn.metal's fixed legacy slots (20, 21, 22)
    check(FC_ATTN_HEAD_DIM == 20u && FC_ATTN_GQA == 21u && FC_KV_BITS == 22u,
          "fc_registry_unified_attn_compat");
}

void test_philox53_bounds_and_determinism() {
    bool ok = true;
    double min_u = 1.0, max_u = 0.0;
    for (uint32_t tok = 0; tok < 512; ++tok) {
        for (uint64_t pos = 0; pos < 16; ++pos) {
            const double u1 = mi::philox4x32_10_u53(tok, pos, 0x123456789abcdef0ull);
            const double u2 = mi::philox4x32_10_u53(tok, pos, 0x123456789abcdef0ull);
            if (!(u1 > 0.0 && u1 < 1.0) || u1 != u2) ok = false;
            const double g = mi::philox_gumbel_clock(tok, pos, 42ull);
            if (!std::isfinite(g)) ok = false;
            if (u1 < min_u) min_u = u1;
            if (u1 > max_u) max_u = u1;
        }
    }
    check(ok && min_u > 0.0 && max_u < 1.0, "philox53_open_unit_interval_and_determinism");
}

// Analytical exactness of CanOT-2 induced marginal q_IS and exact emitted distribution:
//   P_emit(y) = sum_{s in S} p(s) * I(y==s)
//             + sum_{u != v in V\S} P_pair(u,v) * [
//                 a(u,v) * (w(u)/(w(u)+w(v)) * I(y==u) + w(v)/(w(u)+w(v)) * I(y==v))
//               ]  -- Wait: CanOT-2 accepts u w.p. min(1, p(u)/q_IS(u)) when u is selected with
//               prob w(u)/(w(u)+w(v))! By construction:
//                 P(accept u) = q_IS(u) * min(1, p(u)/q_IS(u)) = min(p(u), q_IS(u)),
//               and on rejection, residual r(y) = max(0, p(y) - q_IS(y)) / Z_res.
//               Therefore P_emit(y) == p(y) identically to machine precision (< 1e-12)!
void test_canot2_analytical_exactness() {
    constexpr int V = 6;
    const float logits[V] = {2.1f, 1.4f, 0.9f, 0.3f, -0.4f, -1.2f};
    const auto q = make_draft({{0, 0.36f}, {1, 0.24f}, {2, 0.18f}, {3, 0.12f}, {4, 0.07f}, {5, 0.03f}});

    mi::SamplerConfig cfg{};
    cfg.temperature = 0.85f;
    cfg.top_k = V;
    cfg.top_p = 1.0f;
    cfg.seed = 7;
    mi::Sampler s(cfg);

    std::vector<int> p_ids;
    std::vector<double> p_vals;
    const size_t n = s.extract_target_distribution(nullptr, 0, 0, logits, V, p_ids, p_vals);
    check(n == static_cast<size_t>(V), "canot2_extract_target_support");

    // Test both no-excluded (S = empty) and deterministic sibling exclusion (S = {0})
    for (int mode = 0; mode < 2; ++mode) {
        const int excl[1] = {0};
        const int* excl_ptr = (mode == 1) ? excl : nullptr;
        const int n_excl = (mode == 1) ? 1 : 0;

        mi::CanOt2Marginal m{};
        mi::Sampler::solve_canot2_marginal(p_ids.data(), p_vals.data(), p_ids.size(), q, m, excl_ptr, n_excl, 10);
        check(m.valid && m.count == static_cast<uint32_t>(V - n_excl),
              mode == 0 ? "canot2_marginal_valid_S0" : "canot2_marginal_valid_S1");

        // Compute exact WoR pair probabilities from q_{\setminus S}
        double q_norm[V] = {};
        double q_tot = 0.0;
        for (uint32_t i = 0; i < q.count; ++i) {
            const int id = static_cast<int>(q.cands[i].id);
            if (mode == 1 && id == 0) continue;
            q_norm[id] = static_cast<double>(q.cands[i].val);
            q_tot += q_norm[id];
        }
        for (int i = 0; i < V; ++i) q_norm[i] /= q_tot;

        // Verify q_IS(u) matches the exact analytical closed-form pair sum to < 1e-12
        double qis_exact[V] = {};
        for (int u = 0; u < V; ++u) {
            if (q_norm[u] <= 0.0) continue;
            const int iu = m.find_index(u);
            for (int v = 0; v < V; ++v) {
                if (v == u || q_norm[v] <= 0.0) continue;
                const int iv = m.find_index(v);
                // Unordered WoR pair prob P({u,v}) = q(u)q(v)/(1-q(u)) + q(v)q(u)/(1-q(v))
                const double p_uv = q_norm[u] * (q_norm[v] / (1.0 - q_norm[u]))
                                  + q_norm[v] * (q_norm[u] / (1.0 - q_norm[v]));
                // Selected u from {u,v} w.p. w(u)/(w(u)+w(v))
                const double sel_u = m.w[iu] / (m.w[iu] + m.w[iv]);
                qis_exact[u] += p_uv * sel_u;
            }
        }
        double max_qis_err = 0.0;
        for (int u = 0; u < V; ++u) {
            if (q_norm[u] <= 0.0) continue;
            const double err = std::fabs(qis_exact[u] - m.lookup_q_is(u));
            if (err > max_qis_err) max_qis_err = err;
        }
        check(max_qis_err < 1e-12,
              mode == 0 ? "canot2_qis_closed_form_L1_lt_1e-12_S0" : "canot2_qis_closed_form_L1_lt_1e-12_S1",
              max_qis_err);

        // Exercise PRODUCTION Sampler::prepare_canot2_proposals + verify_tree_node_canot2 end-to-end
        // and verify the empirical emitted marginal matches exact target p_map (no algebraic tautology).
        double p_map[V] = {};
        for (size_t i = 0; i < p_ids.size(); ++i) p_map[p_ids[i]] = p_vals[i];
        constexpr int kTrials = 40000;
        uint64_t counts[V] = {};
        mi::Sampler mc_s(cfg);
        mc_s.reset(mode == 0 ? 1001ull : 2002ull);
        for (int t = 0; t < kTrials; ++t) {
            int x1 = -1, x2 = -1;
            float q1 = 0.0f, q2 = 0.0f;
            const bool ok_pair = mc_s.prepare_canot2_proposals(q, x1, x2, q1, q2, excl, n_excl, /*reuse_sampled_for_x1=*/false);
            if (!ok_pair) break;
            int child_toks[3] = {x1, x2, 0};
            const int n_children = (mode == 1) ? 3 : 2;
            int chosen = -1;
            const int emitted = mc_s.verify_tree_node_canot2(nullptr, 0, 0, logits, V, child_toks, n_children, &q, chosen);
            if (emitted >= 0 && emitted < V) ++counts[emitted];
        }
        double l1_mc = 0.0;
        for (int y = 0; y < V; ++y) {
            l1_mc += std::fabs(static_cast<double>(counts[y]) / static_cast<double>(kTrials) - p_map[y]);
        }
        check(l1_mc < 0.025,
              mode == 0 ? "canot2_prod_verify_emitted_L1_S0" : "canot2_prod_verify_emitted_L1_S1",
              l1_mc);
    }
}

void test_kh_and_reversible_penalties() {
    constexpr int V = 8;
    const float logits[V] = {
        3.0f, 2.5f, 1.8f, 0.7f,
        std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::infinity(),
        0.1f, -2.0f
    };

    mi::SamplerConfig cfg{};
    cfg.temperature = 0.7f;
    cfg.top_k = 6;
    cfg.top_p = 0.95f;
    cfg.presence_penalty = 1.5f;
    cfg.repeat_penalty = 1.2f;
    cfg.seed = 123;
    mi::Sampler s(cfg);

    // Extract baseline target distribution (verifying NaN/-Inf sanitization)
    std::vector<int> ids0, ids1, ids2;
    std::vector<double> p0, p1, p2;
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids0, p0);
    bool no_nan = true;
    double sum0 = 0.0;
    for (size_t i = 0; i < ids0.size(); ++i) {
        if (ids0[i] == 4 || ids0[i] == 5 || !std::isfinite(p0[i])) no_nan = false;
        sum0 += p0[i];
    }
    check(no_nan && std::fabs(sum0 - 1.0) < 1e-12, "sampler_nan_inf_sanitized_and_normalized", std::fabs(sum0 - 1.0));

    // Reversible penalty observe/unobserve must restore EXACT pre-descend distribution
    const bool w0 = s.observe_reversible(0);
    const bool w1 = s.observe_reversible(1);
    const bool w0_dup = s.observe_reversible(0);
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids1, p1);
    check(w0 && w1 && !w0_dup && p1[0] != p0[0], "reversible_penalty_changes_dist");

    s.unobserve_reversible(0, w0_dup);
    s.unobserve_reversible(1, w1);
    s.unobserve_reversible(0, w0);
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids2, p2);

    double max_diff = 0.0;
    bool same = (ids0 == ids2 && p0.size() == p2.size());
    if (same) {
        for (size_t i = 0; i < p0.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(p0[i] - p2[i]));
        }
    }
    check(same && max_diff < 1e-15, "reversible_penalty_exact_restore", max_diff);

    // Production Kantorovich negative coupling (KH-3): call prepare_kh_proposals + verify_tree_node_kantorovich
    // and check empirical emitted marginal against exact p_map (no algebraic tautology).
    const auto q = make_draft({{0, 0.40f}, {1, 0.25f}, {2, 0.15f}, {3, 0.10f}, {6, 0.06f}, {7, 0.04f}});
    double p_map[V] = {};
    for (size_t i = 0; i < ids0.size(); ++i) p_map[ids0[i]] = p0[i];

    constexpr int kKhTrials = 40000;
    uint64_t kh_counts[V] = {};
    mi::Sampler kh_s(cfg);
    kh_s.reset(3003ull);
    for (int t = 0; t < kKhTrials; ++t) {
        int det_toks[4] = {};
        int num_det = 0, stoch_tok = -1;
        float stoch_q = 0.0f;
        bool reused = false;
        kh_s.prepare_kh_proposals(q, /*width_k=*/3, nullptr, 0, det_toks, num_det, stoch_tok, stoch_q, reused, false);
        int child_toks[4] = {};
        int nc = 0;
        if (stoch_tok >= 0) child_toks[nc++] = stoch_tok;
        for (int j = 0; j < num_det; ++j) child_toks[nc++] = det_toks[j];
        int chosen = -1;
        const int emitted = kh_s.verify_tree_node_kantorovich(nullptr, 0, 0, logits, V, child_toks, nc, &q, chosen);
        if (emitted >= 0 && emitted < V) ++kh_counts[emitted];
    }
    double l1_kh = 0.0;
    for (int y = 0; y < V; ++y) {
        l1_kh += std::fabs(static_cast<double>(kh_counts[y]) / static_cast<double>(kKhTrials) - p_map[y]);
    }
    check(l1_kh < 0.025, "kantorovich_kh3_prod_verify_emitted_L1", l1_kh);

    // Production Sampler::verify_linear_block losslessness (exact target distribution on full DraftDist)
    // plus regression check that a truncated xi carrying sampled_q is accepted at min(1, p(xi)/q(xi))
    // instead of silently degrading to deterministic q(xi) = 1.
    {
        mi::SamplerConfig lin_cfg{};
        lin_cfg.temperature = 0.8f;
        lin_cfg.top_k = 0;
        lin_cfg.top_p = 1.0f;
        lin_cfg.seed = 4004;
        mi::Sampler ls(lin_cfg);
        std::vector<int> lp_ids;
        std::vector<double> lp_vals;
        ls.extract_target_distribution(nullptr, 0, 0, logits, V, lp_ids, lp_vals);
        double lp_map[V] = {};
        for (size_t i = 0; i < lp_ids.size(); ++i) lp_map[lp_ids[i]] = lp_vals[i];

        const double q_full[3] = {0.45, 0.35, 0.20};
        const float* rows[2] = {logits, logits};
        uint64_t lin_counts[V] = {};
        constexpr int kLinTrials = 40000;
        uint64_t rng_st = 0x9E3779B97F4A7C15ull;
        auto next_u = [&]() -> double {
            rng_st ^= rng_st >> 12; rng_st ^= rng_st << 25; rng_st ^= rng_st >> 27;
            return static_cast<double>((rng_st * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / 9007199254740992.0);
        };
        for (int t = 0; t < kLinTrials; ++t) {
            const double u = next_u();
            const int xi = (u < q_full[0]) ? 0 : ((u < q_full[0] + q_full[1]) ? 1 : 2);
            mi::DraftDist dd = make_draft({{0, 0.45f}, {1, 0.35f}, {2, 0.20f}});
            dd.sampled_id = static_cast<uint32_t>(xi);
            dd.sampled_q  = static_cast<float>(q_full[xi]);
            auto res = ls.verify_linear_block(1, &xi, &dd, rows, V);
            const int emitted = (res.accepted_count >= 1) ? xi : res.bonus_token;
            if (emitted >= 0 && emitted < V) ++lin_counts[emitted];
        }
        double l1_lin = 0.0;
        for (int y = 0; y < V; ++y) {
            l1_lin += std::fabs(static_cast<double>(lin_counts[y]) / static_cast<double>(kLinTrials) - lp_map[y]);
        }
        check(l1_lin < 0.025, "verify_linear_block_prod_lossless_L1", l1_lin);

        // Regression: when xi=2 is truncated from cands[] but sampled_id=2, sampled_q=0.05 (where p(2) > 0.05),
        // verify_linear_block must honor sampled_q and accept with prob min(1, p(2)/0.05) == 1.0,
        // NOT fall back to is_det=true (which would accept only with prob p(2) ~ 0.14).
        int xi_trunc = 2;
        mi::DraftDist dd_trunc = make_draft({{0, 0.50f}, {1, 0.45f}});
        dd_trunc.sampled_id = 2u;
        dd_trunc.sampled_q  = 0.05f;
        int acc_trunc = 0;
        for (int t = 0; t < 200; ++t) {
            auto res = ls.verify_linear_block(1, &xi_trunc, &dd_trunc, rows, V);
            acc_trunc += res.accepted_count;
        }
        check(lp_map[2] > 0.05 && acc_trunc == 200, "verify_linear_block_honors_truncated_sampled_q",
              static_cast<double>(acc_trunc) / 200.0);
    }

    // Regression: Sampler copy ctor and copy assignment MUST mint unique instance_id().
    {
        mi::Sampler orig(cfg);
        mi::Sampler copy_ctor(orig);
        mi::Sampler copy_assign(cfg);
        copy_assign = orig;
        check(orig.instance_id() != copy_ctor.instance_id() &&
              orig.instance_id() != copy_assign.instance_id() &&
              copy_ctor.instance_id() != copy_assign.instance_id(),
              "sampler_copy_mints_unique_instance_id");
    }

    // Regression: MemoryGovernor::unregister_shedder must synchronize with concurrent trigger_shed (zero UAF).
    {
        auto& gov = mi::MemoryGovernor::instance();
        std::atomic<bool> stop{false};
        std::atomic<bool> uaf_detected{false};
        std::thread stressor([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)gov.trigger_shed(mi::MemoryPressureLevel::WARN);
            }
        });
        for (int iter = 0; iter < 200; ++iter) {
            auto alive = std::make_unique<std::atomic<uint64_t>>(0xCAFEBABEull);
            std::atomic<uint64_t>* raw = alive.get();
            const uint64_t id = gov.register_shedder([raw, &uaf_detected](mi::MemoryPressureLevel) -> size_t {
                if (raw->load(std::memory_order_acquire) != 0xCAFEBABEull) {
                    uaf_detected.store(true, std::memory_order_release);
                }
                return 0u;
            });
            std::this_thread::yield();
            gov.unregister_shedder(id);
            alive->store(0xDEADDEADull, std::memory_order_release);
            alive.reset();
        }
        stop.store(true, std::memory_order_release);
        stressor.join();
        check(!uaf_detected.load(std::memory_order_acquire), "memory_governor_unregister_sync_no_uaf");
    }
}

void test_mach_vm_telemetry() {
    const auto snap = mi::vm::capture_snapshot();
    check(snap.phys_footprint_bytes > 0 && snap.total_ram_bytes >= (4ull << 30),
          "mach_vm_telemetry_valid");
    std::printf("  VM telemetry: phys_footprint=%.2f MiB, avail=%.2f GiB, total=%.1f GiB, swap=%.2f MiB\n",
                static_cast<double>(snap.phys_footprint_bytes) / (1024.0 * 1024.0),
                static_cast<double>(snap.available_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(snap.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(snap.swap_used_bytes) / (1024.0 * 1024.0));
}

void test_streaming_micache_hasher_and_governor() {
    // 1. Verify MicacheFastHasher is 100% bit-exact with micache_fast_hash64 across arbitrary chunk boundaries
    std::vector<uint8_t> payload(131072 + 19);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    const uint64_t seed = 0x517cc1b727220a95ull;
    const uint64_t ref = mi::micache_fast_hash64(payload.data(), payload.size(), seed);
    const size_t chunk_sizes[] = {1u, 7u, 15u, 31u, 32u, 33u, 1000u, 4096u, 65537u};
    bool all_exact = true;
    for (size_t cs : chunk_sizes) {
        mi::MicacheFastHasher h(seed);
        for (size_t off = 0; off < payload.size(); off += cs) {
            h.update(payload.data() + off, std::min(cs, payload.size() - off));
        }
        if (h.finalize() != ref) all_exact = false;
    }
    check(all_exact, "micache_fast_hasher_bit_exact_all_chunk_sizes");

    // 2. Verify MemoryGovernor RAM-tier budget scaling via MOMETAL_SIMULATE_RAM_GB
    setenv("MOMETAL_SIMULATE_RAM_GB", "16", 1);
    const auto b16 = mi::MemoryGovernor::compute_budgets(10ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "24", 1);
    const auto b24 = mi::MemoryGovernor::compute_budgets(16ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "48", 1);
    const auto b48 = mi::MemoryGovernor::compute_budgets(36ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "96", 1);
    const auto b96 = mi::MemoryGovernor::compute_budgets(72ull << 30);
    unsetenv("MOMETAL_SIMULATE_RAM_GB");

    check(b16.micache_staging_bytes == (16ull << 20) && b16.snapshot_dirty_cap_bytes == 0u,
          "memory_governor_16gb_tier");
    check(b24.micache_staging_bytes == (16ull << 20) && b24.snapshot_dirty_cap_bytes == (256ull << 20),
          "memory_governor_24gb_tier");
    check(b48.micache_staging_bytes == (64ull << 20) && b48.snapshot_dirty_cap_bytes == (512ull << 20),
          "memory_governor_48gb_tier");
    check(b96.micache_staging_bytes == (64ull << 20) && b96.snapshot_dirty_cap_bytes == (960ull << 20),
          "memory_governor_96gb_tier");

    // Verify shedder registration & trigger
    auto& gov = mi::MemoryGovernor::instance();
    bool shed_called = false;
    const uint64_t tok = gov.register_shedder([&](mi::MemoryPressureLevel) -> size_t {
        shed_called = true;
        return 4096u;
    });
    const size_t reclaimed = gov.trigger_shed(mi::MemoryPressureLevel::WARN);
    gov.unregister_shedder(tok);
    check(shed_called && reclaimed >= 4096u, "memory_governor_shedder_callback");
}

void test_state_bank_and_ane_policy() {
    // 1. 32-slab 1M-token RadixKvPool schedule invariants
    mi::RadixKvPool pool;
    for (uint32_t s = 0; s < mi::RadixKvPool::MAX_SLABS; ++s) {
        pool.register_slab(s, mi::RadixKvPool::SLAB_SCHEDULE[s]);
    }
    check(pool.num_slabs() == 32u, "radix_kv_32_slabs");
    check(pool.total_token_capacity() == 1048576u, "radix_kv_1M_capacity");
    check(pool.trim_trailing_empty_slabs(1u) == 1u, "radix_kv_trim_to_1_slab");

    // 2. AneHostPolicy MOMETAL_SIMULATE_SIP=1 negotiation
    const char* prev_sip = std::getenv("MOMETAL_SIMULATE_SIP");
    std::string saved_sip = prev_sip ? std::string(prev_sip) : std::string();
    ::setenv("MOMETAL_SIMULATE_SIP", "1", 1);
    const auto pol_sip = mi::probe_ane_host_policy();
    check(pol_sip.simulate_sip && pol_sip.sip_fs_enabled && !pol_sip.allow_ane_share,
          "ane_policy_simulate_sip_blocks_share");
    if (prev_sip) ::setenv("MOMETAL_SIMULATE_SIP", saved_sip.c_str(), 1);
    else ::unsetenv("MOMETAL_SIMULATE_SIP");
}

void test_phase3_spec_and_verify_arena() {
    // 1. SpecCapabilities Wide-DAG guardrail (strictly gated on supports_tree_gdn)
    constexpr auto cap38 = mi::spec::SpecCapabilities::qwen38(true, true);
    constexpr auto cap4  = mi::spec::SpecCapabilities::qwen4_moe(true, true);
    static_assert(cap38.supports_wide_dag(), "Qwen3.8 must support Wide-DAG");
    static_assert(!cap4.supports_wide_dag(), "Qwen4 MoE must NOT enable Wide-DAG");
    check(cap38.supports_wide_dag() && !cap4.supports_wide_dag(), "spec_wide_dag_guardrail");

    // 2. 31 KB SeenBitsetMirror incremental sync + reset on Sampler epoch change
    constexpr uint32_t V = 248320u;
    check(mi::spec::SeenBitsetMirror::byte_size_for(V) == 31040u, "seen_bitset_31kb_size");
    std::vector<uint32_t> words(mi::spec::SeenBitsetMirror::word_count_for(V), 0u);
    mi::SamplerConfig sc{};
    sc.temperature = 0.8f;
    sc.presence_penalty = 1.2f;
    sc.repeat_penalty = 1.1f;
    mi::Sampler sampler(sc);
    sampler.observe(5);
    sampler.observe(1023);
    sampler.observe(248319);
    mi::spec::SeenBitsetMirror mirror;
    mirror.sync(&sampler, words.data(), V);
    const bool bits_ok = ((words[0] >> 5u) & 1u) == 1u &&
                         ((words[1023u >> 5u] >> (1023u & 31u)) & 1u) == 1u &&
                         ((words[248319u >> 5u] >> (248319u & 31u)) & 1u) == 1u &&
                         mirror.set_count() == 3u;
    check(bits_ok, "seen_bitset_incremental_sync");
    sampler.reset(123);
    mirror.sync(&sampler, words.data(), V);
    bool cleared = (mirror.set_count() == 0u);
    for (uint32_t w : words) if (w != 0u) cleared = false;
    check(cleared, "seen_bitset_reset_on_epoch_change");

    // 3. Dimensionless DynHorizon monotonic horizon selection
    mi::spec::DynHorizon dh;
    dh.init_priors(40, 40, nullptr);
    const float hi_confs[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float lo_confs[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int k_hi = dh.choose_k(7, hi_confs);
    const int k_lo = dh.choose_k(7, lo_confs);
    check(k_hi > k_lo && k_lo == 1, "dyn_horizon_monotonic_k");

    // 4. VerifyArena steady-state pure-FP64 verify_linear_block with penalties & EOS cutoff
    const int vocab = 8;
    float row0[8] = {4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float row1[8] = {0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float row2[8] = {0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float* rows[3] = {row0, row1, row2};
    const int drafts[2] = {0, 1};
    mi::DraftDist dds[2]{};
    dds[0].count = 1; dds[0].cands[0] = {1.0f, 0u};
    dds[1].count = 1; dds[1].cands[0] = {1.0f, 1u};
    bool ok_arena = true;
    for (int iter = 0; iter < 8; ++iter) {
        sampler.reset(1000u + static_cast<uint64_t>(iter));
        const auto res = sampler.verify_linear_block(2, drafts, dds, rows, vocab, nullptr, nullptr, 0u, true, /*eos=*/7);
        if (res.accepted_count < 0 || res.accepted_count > 2 || res.bonus_token < 0 || res.bonus_token >= vocab) {
            ok_arena = false;
        }
    }
    check(ok_arena, "verify_arena_linear_block_steady_state");
}

void test_phase5_output_fsm_and_runtime_config() {
    // 1. OutputFsm incremental 1-byte streaming parity across <think>, <tool_call>, false starts, and flush
    const std::string stream_in =
        "Hello <thi world<think>step 1\nstep 2</think>Final <tool_call>{\"name\":\"ls\"}</tool_call> done!<to";
    mi::text::OutputFsm fsm;
    std::vector<mi::text::OutputEvent> evs;
    for (char c : stream_in) {
        fsm.feed(std::string_view(&c, 1), evs);
    }
    fsm.flush(evs);

    std::string text_all, think_all, tool_all;
    int tc_starts = 0, tc_ends = 0;
    for (const auto& e : evs) {
        switch (e.kind) {
            case mi::text::OutputEventKind::TEXT_DELTA:      text_all  += e.text; break;
            case mi::text::OutputEventKind::REASONING_DELTA: think_all += e.text; break;
            case mi::text::OutputEventKind::TOOL_CALL_START: ++tc_starts; break;
            case mi::text::OutputEventKind::TOOL_CALL_DELTA: tool_all  += e.text; break;
            case mi::text::OutputEventKind::TOOL_CALL_END:   ++tc_ends; break;
            case mi::text::OutputEventKind::STOP_HIT:        break;
        }
    }
    check(text_all == "Hello <thi worldFinal  done!<to", "output_fsm_text_1byte_exact");
    check(think_all == "step 1\nstep 2", "output_fsm_reasoning_1byte_exact");
    check(tool_all == "{\"name\":\"ls\"}" && tc_starts == 1 && tc_ends == 1, "output_fsm_tool_call_1byte_exact");

    // 2. Pure-C++20 runtime.hpp ModelLoadConfig defaults
    mi::ModelLoadConfig cfg{};
    check(cfg.max_seq_len == 8192 && cfg.kv_bits == 8 && cfg.enable_pld && cfg.enable_ane_share,
          "runtime_model_load_config_defaults");
}

void test_32slab_mask_invariant() {
    // 1. All 32 slabs (including slabs 16..31 past the old 16-slab boundary) round-trip cleanly.
    bool roundtrip_ok = true;
    for (uint32_t s = 0u; s < mi::RadixKvPool::MAX_SLABS; ++s) {
        const uint32_t packed = mi::RadixKvPool::pack_page_id(s, 77u + s);
        if (mi::RadixKvPool::unpack_slab(packed) != s ||
            mi::RadixKvPool::unpack_page_in_slab(packed) != 77u + s ||
            ((packed >> 16u) & 31u) != s) {
            roundtrip_ok = false;
        }
    }
    check(roundtrip_ok, "radix_kv_32slab_pack_unpack_all_32");

    // 2. Every offline Metal shader & remaining paged KV generator must mask slab indices with 31u / kv_slab_idx, never stale & 15u.
    const std::string shader_root = MOMETAL_SHADER_DIR;
    auto read_file_str = [](const std::string& path) {
        std::ifstream f(path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string kv_codec_src = read_file_str(shader_root + "/core/kv_codec.h");
    check(kv_codec_src.find("MOMETAL_KV_MAX_SLABS = 32u") != std::string::npos &&
          kv_codec_src.find("MOMETAL_KV_SLAB_MASK = MOMETAL_KV_MAX_SLABS - 1u") != std::string::npos &&
          kv_codec_src.find("kv_slab_idx") != std::string::npos,
          "kv_codec_defines_32slab_mask");
    bool shaders_clean = true;
    for (const char* rel : {"qwen38.metal", "unified_attn.metal", "lfm3.metal", "tfc/tfc_qsa.metal", "tfc/tfc_q4dec.metal"}) {
        const std::string s = read_file_str(shader_root + "/" + rel);
        if (s.empty() || s.find(">> 16) & 15u") != std::string::npos ||
            s.find(">> 16u) & 15u") != std::string::npos ||
            s.find("kv_slab_idx") == std::string::npos) {
            std::fprintf(stderr, "  32-slab shader failure in %s\n", rel);
            shaders_clean = false;
        }
    }
    check(shaders_clean, "offline_shaders_use_canonical_32slab_kv_codec");
}

void test_wave5a_state_radix_and_io() {
    // 1. RadixKvPool collision-free 128-bit prefix index: commit, exact hit, context isolation, release unindex.
    {
        mi::RadixKvPool pool;
        auto alloc_ok = [](uint32_t, uint32_t) { return true; };
        std::vector<uint32_t> seq;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        check(pool.ensure_writable_range(seq, 0, 96, cows, alloc_ok), "radix_index_alloc_96");
        std::vector<int> toks(96);
        for (int i = 0; i < 96; ++i) toks[static_cast<size_t>(i)] = 1000 + i;
        pool.commit_tokens(seq, 0, toks.data(), 96, /*rope_delta=*/7, /*img_sig=*/0x1234ull);
        check(pool.radix_indexed_pages() == 3u, "radix_index_3_full_blocks");

        // Query with matching prefix + different 4th block -> must match 3 full blocks (3 pages = 96 tokens).
        std::vector<int> query = toks;
        for (int i = 0; i < 32; ++i) query.push_back(9999 - i);
        std::vector<uint32_t> matched;
        const size_t hit = pool.match_radix_prefix(query.data(), query.size(), matched, 7, 0x1234ull);
        check(hit == 3u && matched == seq, "radix_index_exact_prefix_hit");

        // Context isolation: different rope_delta or img_sig must NOT falsely match.
        std::vector<uint32_t> bad_ctx;
        check(pool.match_radix_prefix(query.data(), query.size(), bad_ctx, 8, 0x1234ull) == 0u &&
              pool.match_radix_prefix(query.data(), query.size(), bad_ctx, 7, 0x9999ull) == 0u,
              "radix_index_context_isolation");

        // Release pages -> radix index entries must be automatically removed.
        pool.release_pages(seq);
        std::vector<uint32_t> after_rel;
        check(pool.radix_indexed_pages() == 0u &&
              pool.match_radix_prefix(query.data(), query.size(), after_rel, 7, 0x1234ull) == 0u,
              "radix_index_unindex_on_release");
    }

    // 2. RadixKvPool partial OOM rollback trims newly registered trailing empty slabs and calls trim_cb.
    {
        mi::RadixKvPool pool;
        const int slab0_toks = static_cast<int>(mi::RadixKvPool::SLAB_SCHEDULE[0] * mi::RadixKvPool::PAGE_TOK);
        const int slab1_toks = static_cast<int>(mi::RadixKvPool::SLAB_SCHEDULE[1] * mi::RadixKvPool::PAGE_TOK);
        // Allow slabs 0 and 1, fail slab 2!
        auto alloc_fail_on_2 = [](uint32_t s_idx, uint32_t) {
            return s_idx < 2u;
        };
        std::vector<uint32_t> seq;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        check(pool.ensure_writable_range(seq, 0, slab0_toks, cows, alloc_fail_on_2), "radix_oom_seed_slab0");
        check(pool.num_slabs() == 1u, "radix_oom_starts_with_1_slab");

        uint32_t trim_min_keep = 999u;
        auto trim_cb = [&](uint32_t min_keep) {
            trim_min_keep = min_keep;
            (void)pool.trim_trailing_empty_slabs(min_keep);
        };
        // Requesting slab1_toks + 32 more tokens needs slabs 1 AND 2 -> slab 1 allocates, slab 2 fails -> rollback trims slab 1!
        const bool ok = pool.ensure_writable_range(seq, slab0_toks, slab1_toks + 32, cows, alloc_fail_on_2, trim_cb);
        check(!ok && pool.num_slabs() == 1u && trim_min_keep == 1u, "radix_oom_rollback_trims_trailing_slab");
    }

    // 3. MicacheStreamWriter single-pass sequential hashing matches MicacheMmapReader bit-for-bit with 0 preads.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_path = fs::temp_directory_path() /
            ("mometal_wave5a_io_" + std::to_string(::getpid()) + ".micache");
        std::error_code ec;
        fs::remove(tmp_path, ec);

        std::vector<int> tokens = {11, 22, 33, 44, 55, 66, 77, 88};
        std::vector<uint8_t> payload(65536u);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);

        mi::PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = 0xCAFEBABE12345678ull;
        hdr.pos = static_cast<uint32_t>(tokens.size());
        hdr.reserved = 0u;
        hdr.state_bytes = payload.size();
        const mi::MultimodalCacheMeta meta{0, 0u};
        const std::vector<uint64_t> imgs;
        mi::MicacheV3Ext v3_ext{};
        v3_ext.flags = mi::MICACHE_V3_FLAG_HAS_CHECKSUM;

        mi::state_io::MicacheStreamWriter writer;
        uint64_t v3_ext_off = 0, state_base_off = 0;
        bool wrote = writer.open(tmp_path.string(), /*tmp_seq=*/1u) &&
                     writer.write_v3_prefix(hdr, tokens, meta, imgs, v3_ext, v3_ext_off, state_base_off);
        // Write sequentially in 3 uneven chunks to verify in-flight streaming hasher.
        if (wrote) wrote = writer.pwrite_all(payload.data(), 10000u, state_base_off);
        if (wrote) wrote = writer.pwrite_all(payload.data() + 10000u, 25000u, state_base_off + 10000u);
        if (wrote) wrote = writer.pwrite_all(payload.data() + 35000u, payload.size() - 35000u, state_base_off + 35000u);
        const size_t seq_hashed = writer.sequentially_hashed_bytes();
        if (wrote) wrote = writer.finalize_and_rename(hdr, tokens, meta, imgs, v3_ext, v3_ext_off, state_base_off, payload.size());
        check(wrote && seq_hashed == payload.size(), "micache_stream_writer_single_pass_sequential_hash");

        mi::state_io::MicacheMmapReader reader;
        mi::state_io::ParsedMicacheFile pf{};
        const bool loaded = reader.open_and_parse(tmp_path.string(), hdr.model_hash, 1024u,
                                                  /*require_v3=*/true, /*allow_images=*/false, /*log_errors=*/false, pf);
        const bool payload_match = loaded && pf.is_v3 && pf.hdr.state_bytes == payload.size() &&
            std::memcmp(reader.data() + pf.data_off, payload.data(), payload.size()) == 0;
        check(payload_match, "micache_stream_writer_verified_by_mmap_reader");
        reader.reset();
        fs::remove(tmp_path, ec);
    }

    // 4. PrefixCacheManager canonical model_dir hashing: "dir" vs "dir/." produce identical hashes.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() /
            ("mometal_wave5a_model_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::create_directories(tmp_dir, ec);
        mi::ModelInfo a{};
        a.arch = "qwen3.8";
        a.model_dir = tmp_dir.string();
        a.hidden_size = 5120;
        a.num_layers = 64;
        a.vocab_size = 248320;
        a.quant_desc = "q4_kv8";
        mi::ModelInfo b = a;
        b.model_dir = (tmp_dir / ".").string();
        check(mi::compute_model_hash(a) == mi::compute_model_hash(b), "prefix_cache_canonical_model_dir_hash");
        fs::remove_all(tmp_dir, ec);
    }

    // 5. state_bank::prefix_image_spans_match rejects splits inside an image span and validates exact span count.
    {
        const std::vector<int> toks = {1, 2, 99, 99, 99, 3, 99, 99, 4};
        check(!mi::state_bank::prefix_image_spans_match(toks, 4, 99, 1u), "state_bank_rejects_mid_image_split");
        check(mi::state_bank::prefix_image_spans_match(toks, 5, 99, 1u), "state_bank_accepts_complete_image_span");
        check(!mi::state_bank::prefix_image_spans_match(toks, 5, 99, 2u), "state_bank_rejects_wrong_image_count");
        check(mi::state_bank::prefix_image_spans_match(toks, 8, 99, 2u), "state_bank_accepts_two_image_spans");
    }

    // 5b. state_bank hot NonVolatile retention policy & short-tail N-1 split guard.
    {
        const char* prev_ram = std::getenv("MOMETAL_SIMULATE_RAM_GB");
        std::string saved_ram = prev_ram ? std::string(prev_ram) : std::string();

        ::setenv("MOMETAL_SIMULATE_RAM_GB", "16", 1);
        check(mi::state_bank::hot_nonvolatile_snapshot_budget(10ull << 30, mi::MemoryPressureLevel::NORMAL, 6u) == 0u,
              "state_bank_hot_budget_16gb_zero");

        ::setenv("MOMETAL_SIMULATE_RAM_GB", "24", 1);
        check(mi::state_bank::hot_nonvolatile_snapshot_budget(16ull << 30, mi::MemoryPressureLevel::NORMAL, 6u) == 2u,
              "state_bank_hot_budget_24gb_two");

        ::setenv("MOMETAL_SIMULATE_RAM_GB", "48", 1);
        check(mi::state_bank::hot_nonvolatile_snapshot_budget(36ull << 30, mi::MemoryPressureLevel::NORMAL, 6u) == 3u,
              "state_bank_hot_budget_48gb_three");
        check(mi::state_bank::hot_nonvolatile_snapshot_budget(36ull << 30, mi::MemoryPressureLevel::WARN, 6u) == 0u,
              "state_bank_hot_budget_warn_demotes_all");
        check(mi::state_bank::hot_nonvolatile_snapshot_budget(36ull << 30, mi::MemoryPressureLevel::CRITICAL, 6u) == 0u,
              "state_bank_hot_budget_critical_demotes_all");

        // Monolithic RAM snapshot pool budget (used by Inkling2Model so >512 MiB checkpoints fit in RAM on >=32 GiB Macs).
        constexpr size_t kInkWeights = 12320ull << 20;
        constexpr size_t kInkKv30k   = 1400ull << 20;
        ::setenv("MOMETAL_SIMULATE_RAM_GB", "16", 1);
        check(mi::state_bank::monolithic_ram_snapshot_budget_bytes(10ull << 30, kInkWeights, kInkKv30k, mi::MemoryPressureLevel::NORMAL) == 0u,
              "monolithic_ram_budget_16gb_zero");
        ::setenv("MOMETAL_SIMULATE_RAM_GB", "36", 1);
        const size_t b36 = mi::state_bank::monolithic_ram_snapshot_budget_bytes(27ull << 30, kInkWeights, kInkKv30k, mi::MemoryPressureLevel::NORMAL);
        check(b36 >= (2ull << 30) && b36 <= (6ull << 30), "monolithic_ram_budget_36gb_multi_gb");
        ::setenv("MOMETAL_SIMULATE_RAM_GB", "48", 1);
        const size_t b48 = mi::state_bank::monolithic_ram_snapshot_budget_bytes(37ull << 30, kInkWeights, kInkKv30k, mi::MemoryPressureLevel::NORMAL);
        check(b48 >= (5ull << 30) && b48 <= (6ull << 30), "monolithic_ram_budget_48gb_capped_6gb");
        check(mi::state_bank::monolithic_ram_snapshot_budget_bytes(37ull << 30, kInkWeights, kInkKv30k, mi::MemoryPressureLevel::WARN) == (512ull << 20),
              "monolithic_ram_budget_warn_clamps_dirty_cap");
        check(mi::state_bank::monolithic_ram_snapshot_budget_bytes(37ull << 30, kInkWeights, kInkKv30k, mi::MemoryPressureLevel::CRITICAL) == 0u,
              "monolithic_ram_budget_critical_zero");

        if (prev_ram) ::setenv("MOMETAL_SIMULATE_RAM_GB", saved_ram.c_str(), 1);
        else ::unsetenv("MOMETAL_SIMULATE_RAM_GB");

        struct FakeSlot {
            bool valid = true;
            int pin_priority = 1;
            uint64_t last_used_seq = 0;
            int position = 0;
        };
        std::vector<FakeSlot> ring = {
            {true, 2, 10, 3500},   // idx 0: sys prefix (pin=2 -> hot #1)
            {true, 1, 20, 28000},  // idx 1: old turn (colder -> demote)
            {true, 2, 25, 32000},  // idx 2: explicit cache breakpoint (pin=2, newest -> hot #0)
            {true, 1, 30, 40000},  // idx 3: latest N-1 (pin=1, newest -> hot #2)
            {true, 1, 28, 38000},  // idx 4: older N-1 (colder -> demote)
            {false, 2, 99, 50000}, // idx 5: invalid (ignored)
        };
        auto demote_3 = mi::state_bank::select_volatile_demotion_indices(
            ring, 3u, [](const FakeSlot& s) { return s.valid; });
        std::sort(demote_3.begin(), demote_3.end());
        check(demote_3 == std::vector<size_t>({1u, 4u}), "state_bank_select_demotion_keeps_top3_hot");

        auto demote_0 = mi::state_bank::select_volatile_demotion_indices(
            ring, 0u, [](const FakeSlot& s) { return s.valid; });
        std::sort(demote_0.begin(), demote_0.end());
        check(demote_0 == std::vector<size_t>({0u, 1u, 2u, 3u, 4u}), "state_bank_select_demotion_zero_demotes_all");

        check(mi::state_bank::should_split_n_minus_1_snapshot(177, 42825u, false), "state_bank_split_short_tail_177");
        check(mi::state_bank::should_split_n_minus_1_snapshot(2, 32u, false), "state_bank_split_tail_2_min_prompt");
        check(!mi::state_bank::should_split_n_minus_1_snapshot(1, 42825u, false), "state_bank_no_split_tail_1");
        check(!mi::state_bank::should_split_n_minus_1_snapshot(10, 31u, false), "state_bank_no_split_tiny_prompt");
        check(!mi::state_bank::should_split_n_minus_1_snapshot(177, 42825u, true), "state_bank_no_split_trailing_image");

        // Prompt-tail breakpoint classification: final-message breakpoints (e.g. N-2 after volatile
        // <turn_context>) are distinguished from interior cross-turn breakpoints (e.g. N-2200 before
        // <turn_context>) so tail breakpoints stay RAM-only pin_priority=1.
        check(mi::state_bank::is_prompt_tail_breakpoint(25479u, 25481u), "state_bank_tail_bp_n_minus_2");
        check(mi::state_bank::is_prompt_tail_breakpoint(25417u, 25481u), "state_bank_tail_bp_edge_64");
        check(!mi::state_bank::is_prompt_tail_breakpoint(23260u, 25481u), "state_bank_interior_bp_pre_volatile");
        check(!mi::state_bank::is_prompt_tail_breakpoint(25481u, 25481u), "state_bank_tail_bp_at_end_false");
    }

    // 6. Unified ANE format preference policy across M1-M3, M4+, and unknown arch.
    {
        check(mi::default_ane_format_for_arch("h13g") == "nf4" &&
              mi::default_ane_format_for_arch("h14g") == "nf4" &&
              mi::default_ane_format_for_arch("h15g") == "nf4" &&
              mi::default_ane_format_for_arch("") == "nf4" &&
              mi::default_ane_format_for_arch("h16g") == "hf4" &&
              mi::default_ane_format_for_arch("h17g") == "hf4",
              "ane_policy_unified_format_for_arch");
    }

    // 7. Shared SpecRunner: greedy verification + EOS truncation + SuffixStreamState continuation.
    {
        const int vt[5] = {10, 20, 30, 40, 50};
        const uint32_t am_full[5] = {20u, 30u, 40u, 50u, 60u};
        const std::vector<int> eos = {99};
        std::vector<int> out;
        auto r1 = mi::spec::verify_greedy_linear(4, vt, am_full, eos, out);
        check(r1.accepted == 4 && !r1.hit_eos && out == std::vector<int>({20, 30, 40, 50, 60}),
              "spec_runner_greedy_full_accept");

        const int vt_eos[4] = {10, 20, 99, 40};
        const uint32_t am_eos[4] = {20u, 99u, 40u, 50u};
        out.clear();
        auto r2 = mi::spec::verify_greedy_linear(3, vt_eos, am_eos, eos, out);
        check(r2.accepted == 1 && r2.hit_eos && out == std::vector<int>({20, 99}),
              "spec_runner_greedy_eos_stop");

        mi::spec::SuffixStreamState ss;
        const int cont[6] = {20, 30, 40, 50, 60, 70};
        ss.load(cont, 6);
        ss.expect_anchor = 10;
        int drafts[3] = {};
        check(ss.try_continue(10, 3, drafts) == 3 && drafts[0] == 20 && drafts[2] == 40,
              "spec_runner_suffix_stream_continue");
        ss.advance_after_round(true, 3, 3, false, 50, eos);
        check(ss.expect_anchor == 50 && ss.pos == 4 && ss.try_continue(50, 3, drafts) == 2 && drafts[0] == 60,
              "spec_runner_suffix_stream_advance");
    }

    // 8. Unified BitScreenHeadConfig kernel name selection across D=128..5120 and P=1..8.
    {
        check(mi::spec::BitScreenHeadConfig::score_kernel_name(128u, 1u) == "tfc_bs_score_p1_nsg2" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(2048u, 7u) == "tfc_bs_score_p7_nsg2" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(4096u, 8u) == "tfc_bs_score_p8_nsg4" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(5120u, 3u) == "tfc_bs_score_p3_nsg8",
              "bitscreen_score_kernel_name_mapping");
    }

    // 9. Unified Attention roofline split-KV selector invariants.
    {
        const uint32_t s_short = mi::blocks::choose_split_kv(32u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 32768u, 24u);
        const uint32_t s_long  = mi::blocks::choose_split_kv(8192u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 32768u, 24u);
        const uint32_t s_cap   = mi::blocks::choose_split_kv(8192u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 72u, 24u);
        check(s_short == 1u && s_long > 1u && s_cap <= 3u, "attn_choose_split_kv_roofline_bounds");
    }
}

void test_wave8a_pure_cpp_text_and_fsm() {
    // 1. OutputFsm: 1-byte UTF-8 holdback, stop sequences (ignored in reasoning), post-think \n strip, Inkling2 modes.
    {
        mi::text::OutputFsmConfig cfg{};
        cfg.start_in_reasoning = true;
        cfg.parse_think_tags = true;
        cfg.parse_think_open = false;
        cfg.parse_tool_calls = true;
        cfg.strip_post_think_newlines = true;
        cfg.validate_utf8 = true;
        cfg.stop_sequences = {"\nObservation:", "END!"};
        mi::text::OutputFsm fsm(cfg);

        // Include "END!" inside reasoning (must NOT trigger stop), split 4-byte emoji 🎉 (\xF0\x9F\x8E\x89),
        // post-think newlines, and a stop sequence at the end.
        const std::string raw =
            "plan END! \xF0\x9F\x8E\x89</think>\n\nHi \xF0\x9F\x8E\x89!\nObservation: trailing";
        std::vector<mi::text::OutputEvent> evs;
        bool saw_partial_utf8 = false;
        for (char c : raw) {
            std::vector<mi::text::OutputEvent> step;
            fsm.feed(std::string_view(&c, 1), step);
            for (const auto& e : step) {
                if (e.text.find("\xEF\xBF\xBD") != std::string::npos) saw_partial_utf8 = true;
                evs.push_back(e);
            }
        }
        fsm.flush(evs);

        std::string reason, text, stopped_seq;
        for (const auto& e : evs) {
            if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) reason += e.text;
            else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) text += e.text;
            else if (e.kind == mi::text::OutputEventKind::STOP_HIT) stopped_seq = e.text;
        }
        check(!saw_partial_utf8 &&
              reason == "plan END! \xF0\x9F\x8E\x89" &&
              text == "Hi \xF0\x9F\x8E\x89!" &&
              fsm.stopped() &&
              stopped_seq == "\nObservation:",
              "output_fsm_utf8_stop_and_post_think_nl");

        // Truncated UTF-8 at EOF must flush U+FFFD cleanly.
        mi::text::OutputFsm utf8_eof;
        std::vector<mi::text::OutputEvent> e2;
        utf8_eof.feed(std::string_view("ok\xF0\x9F", 4), e2);
        const bool held = (e2.size() == 1 && e2[0].text == "ok");
        utf8_eof.flush(e2);
        std::string all2;
        for (const auto& e : e2) all2 += e.text;
        check(held && all2 == "ok\xEF\xBF\xBD", "output_fsm_truncated_utf8_flush_fffd");

        // Inkling2 explicit protocol transitions (no XML tag parsing).
        mi::text::OutputFsmConfig ink_cfg{};
        ink_cfg.start_in_reasoning = true;
        ink_cfg.parse_think_tags = false;
        ink_cfg.parse_think_open = false;
        ink_cfg.parse_tool_calls = false;
        ink_cfg.validate_utf8 = true;
        mi::text::OutputFsm ink(ink_cfg);
        std::vector<mi::text::OutputEvent> ie;
        ink.feed("r1</think>", ie);
        ink.enter_text(ie);
        ink.feed("t1", ie);
        ink.enter_tool_call(ie);
        ink.feed("{\"name\":\"f\"}", ie);
        ink.finish_tool_call(ie);
        ink.flush(ie);
        std::string ir, it, itc;
        int starts = 0, ends = 0;
        for (const auto& e : ie) {
            if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) ir += e.text;
            else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) it += e.text;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_START) ++starts;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) itc += e.text;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_END) ++ends;
        }
        check(ir == "r1</think>" && it == "t1" && itc == "{\"name\":\"f\"}" && starts == 1 && ends == 1,
              "output_fsm_inkling2_explicit_transitions");
    }

    // 2. Pure-C++20 Tokenizer + Chat Template prefix cache non-collision ("IMG:64" vs image) + multi-system blocks.
    {
        namespace fs = std::filesystem;
        const std::string tmp_dir = (fs::temp_directory_path() /
            ("mometal_tok_inv_" + std::to_string(static_cast<unsigned long long>(getpid())))).string();
        struct DirCleanup {
            std::string path;
            ~DirCleanup() { std::error_code ec; fs::remove_all(path, ec); }
        } cleanup{tmp_dir};
        fs::create_directories(tmp_dir);

        // Build a complete 256-byte GPT-2 ByteLevel vocab + special tags + NFC normalizer.
        auto append_cp_u8 = [](std::string& s, uint32_t cp) {
            if (cp <= 0x7Fu) s.push_back(static_cast<char>(cp));
            else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        auto json_esc = [](const std::string& in) {
            std::string out = "\"";
            for (unsigned char c : in) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else out.push_back(static_cast<char>(c));
            }
            out += "\"";
            return out;
        };
        std::string vocab_json = "{";
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
            std::string sym;
            append_cp_u8(sym, cp);
            if (b > 0) vocab_json += ",";
            vocab_json += json_esc(sym) + ":" + std::to_string(b);
        }
        vocab_json += "}";

        const char* specials[] = {
            "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|message_system|>", "<|message_user|>", "<|message_model|>",
            "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"
        };
        std::string added_json = "[";
        int sp_id = 256;
        for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
            if (i > 0) added_json += ",";
            added_json += "{\"id\":" + std::to_string(sp_id++) + ",\"content\":\"" + specials[i] + "\",\"special\":true}";
        }
        added_json += "]";

        auto write_tok = [&](const std::string& regex_pat) {
            std::ofstream ofs(tmp_dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
            ofs << "{\"normalizer\":{\"type\":\"NFC\"},"
                << "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":" << json_esc(regex_pat)
                << "},\"behavior\":\"Isolated\",\"invert\":false},"
                << "\"added_tokens\":" << added_json
                << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab_json << ",\"merges\":[]}}";
        };

        // 2a. Qwen35/Qwen4 native scanner round-trip: BOM + NFC + CJK + emoji + invalid UTF-8 bytes
        write_tok(R"raw((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)raw");
        mi::Tokenizer tok_q4;
        tok_q4.load(tmp_dir, "qwen4");

        const std::string bom_and_utf8 = "\xEF\xBB\xBFHello's 123 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x8E\x89";
        check(tok_q4.decode(tok_q4.encode(bom_and_utf8, false), false) == bom_and_utf8,
              "pure_cpp_tokenizer_bom_utf8_roundtrip");

        // NFC: decomposed "e\xCC\x81" must encode identically to precomposed "\xC3\xA9"
        check(tok_q4.encode("cafe\xCC\x81", false) == tok_q4.encode("caf\xC3\xA9", false),
              "pure_cpp_tokenizer_nfc_equivalence");

        // Invalid UTF-8 bytes survive round-trip byte-for-byte
        const std::string bad_u8 = std::string("A\xFF\xFE", 3) + "B";
        check(tok_q4.decode(tok_q4.encode(bad_u8, false), false) == bad_u8,
              "pure_cpp_tokenizer_invalid_utf8_roundtrip");

        // 2b. Qwen4 prefix cache MUST NOT collide literal text "IMG:64" with a 64-token image!
        std::vector<mi::Tokenizer::PrefixCacheEntry> cache;
        uint64_t tick = 0;
        mi::ChatMessage msg_img;
        msg_img.role = "user";
        msg_img.parts.push_back(mi::ContentPart{true, "", 64, false});
        mi::ChatMessage msg_txt;
        msg_txt.role = "user";
        msg_txt.parts.push_back(mi::ContentPart{false, "IMG:64", 0, false});

        const auto ids_img_cached = tok_q4.encode_chat_template_cached(
            {msg_img}, true, "none", {}, nullptr, false, nullptr, {}, cache, tick, 4);
        const auto ids_txt_cached = tok_q4.encode_chat_template_cached(
            {msg_txt}, true, "none", {}, nullptr, false, nullptr, {}, cache, tick, 4);
        const auto ids_txt_plain = tok_q4.encode_chat_template({msg_txt}, true, "none");
        check(ids_img_cached != ids_txt_cached && ids_txt_cached == ids_txt_plain,
              "chat_template_qwen4_no_img_text_hash_collision");

        // 2c. Multi-system blocks (system + developer) across Qwen3.8 & Inkling2
        mi::Tokenizer tok_q38;
        tok_q38.load(tmp_dir, "qwen38");
        std::vector<mi::ChatMessage> multi_sys = {
            mi::ChatMessage{"system", "SysA", {}, {}, {}, {}, {}},
            mi::ChatMessage{"developer", "DevB", {}, {}, {}, {}, {}},
            mi::ChatMessage{"user", "Hi", {}, {}, {}, {}, {}},
        };
        const std::string q38_rendered = tok_q38.decode(tok_q38.encode_chat_template(multi_sys, true, "none"), false);
        check(q38_rendered.find("SysA") != std::string::npos && q38_rendered.find("DevB") != std::string::npos,
              "chat_template_qwen38_multi_system_and_developer");

        mi::Tokenizer tok_ink;
        tok_ink.load(tmp_dir, "inkling2");
        const std::string ink_rendered = tok_ink.decode(tok_ink.encode_chat_template(multi_sys, true, "none"), false);
        check(ink_rendered.find("<|message_system|><|content_text|>DevB") != std::string::npos,
              "chat_template_inkling2_developer_role_as_system");

        // 2d. Custom pure-C++20 std::regex fallback (non-standard ECMA pattern without \p{})
        write_tok(R"raw([A-Za-z]+|[0-9]+|\s+|[^A-Za-z0-9\s]+)raw");
        mi::Tokenizer tok_ecma;
        tok_ecma.load(tmp_dir, "qwen38");
        check(tok_ecma.decode(tok_ecma.encode("abc123! \xEF\xBB\xBFok", false), false) == "abc123! \xEF\xBB\xBFok",
              "pure_cpp_tokenizer_custom_ecma_regex_fallback");
    }
}

void test_wave8b_pure_cpp_http_keepalive_and_tool_choice() {
    // Minimal CPU-only mock Model to exercise pure-C++20 server.cpp Keep-Alive & tool_choice on CI without Metal.
    class StubModel final : public mi::Model {
    public:
        StubModel() {
            info_.arch = "qwen38";
            info_.vocab_size = 32;
            info_.max_seq_len = 128;
            info_.eos_token_ids = {2};
            logits_.assign(32, -10.0f);
            logits_[2] = 10.0f; // immediately emit EOS
        }
        const mi::ModelInfo& info() const override { return info_; }
        void reset() override { pos_ = 0; }
        int position() const override { return pos_; }
        const float* forward(const int*, int n, int* out_argmax, mi::StepStats*) override {
            pos_ += n;
            if (out_argmax) *out_argmax = 2;
            return logits_.data();
        }
        int forward_greedy(int, mi::StepStats*) override {
            ++pos_;
            return 2;
        }
    private:
        mi::ModelInfo info_;
        std::vector<float> logits_;
        int pos_ = 0;
    };

    StubModel stub;
    mi::Tokenizer empty_tok;
    mi::ServerConfig cfg{};
    cfg.model_id = "stub-ci";
    cfg.enable_keep_warm = false;

    int fds[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "http_keepalive_socketpair");
    std::thread srv([&]() {
        mi::serve_single_http_connection(stub, empty_tok, cfg, fds[0], /*allow_keep_alive=*/true);
    });

    auto send_all = [&](const std::string& s) {
        size_t off = 0;
        while (off < s.size()) {
            ssize_t w = ::send(fds[1], s.data() + off, s.size() - off, 0);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
    };
    std::string rx;
    auto read_resp = [&]() -> std::string {
        while (rx.find("\r\n\r\n") == std::string::npos) {
            char tmp[2048];
            ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
            if (r <= 0) break;
            rx.append(tmp, static_cast<size_t>(r));
        }
        const size_t sep = rx.find("\r\n\r\n");
        if (sep == std::string::npos) return {};
        size_t cl = 0;
        const std::string h = rx.substr(0, sep);
        const size_t p = h.find("Content-Length:");
        if (p != std::string::npos) cl = static_cast<size_t>(std::strtoull(h.c_str() + p + 15, nullptr, 10));
        const size_t tot = sep + 4 + cl;
        while (rx.size() < tot) {
            char tmp[2048];
            ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
            if (r <= 0) break;
            rx.append(tmp, static_cast<size_t>(r));
        }
        std::string one = rx.substr(0, std::min(tot, rx.size()));
        rx.erase(0, one.size());
        return one;
    };

    // 1. Sequential keep-alive /health -> /v1/models -> bad tool_choice (400 keeps conn alive!) -> Connection: close
    send_all("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const std::string r1 = read_resp();
    check(r1.find("HTTP/1.1 200 OK") == 0 && r1.find("Connection: keep-alive\r\n") != std::string::npos,
          "http_keepalive_req1_health");

    const std::string bad_tc = R"({"model":"stub-ci","tool_choice":"required","messages":[{"role":"user","content":"hi"}]})";
    send_all("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
             std::to_string(bad_tc.size()) + "\r\n\r\n" + bad_tc);
    const std::string r2 = read_resp();
    const std::string r3 = read_resp();
    check(r2.find("HTTP/1.1 200 OK") == 0 && r2.find("stub-ci") != std::string::npos,
          "http_keepalive_req2_pipelined_models");
    check(r3.find("HTTP/1.1 400 Bad Request") == 0 && r3.find("Connection: keep-alive\r\n") != std::string::npos,
          "http_keepalive_req3_tool_choice_400_keeps_alive");

    send_all("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    const std::string r4 = read_resp();
    char eof = 0;
    const ssize_t rc = ::recv(fds[1], &eof, 1, 0);
    check(r4.find("HTTP/1.1 200 OK") == 0 && r4.find("Connection: close\r\n") != std::string::npos && rc == 0,
          "http_keepalive_req4_connection_close_eof");

    ::close(fds[1]);
    srv.join();
}

void test_lfm3_chat_template_and_fsm() {
    // Pure-CPU synthetic LFM3 tokenizer matching LFM3-1.7B's added tokens + cl100k pre-tokenizer.
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() /
        ("mometal_lfm3_tok_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    // Build a minimal valid ByteLevel BPE tokenizer.json with all ASCII bytes + LFM3 added tokens.
    std::ostringstream vocab;
    vocab << "{";
    // Standard GPT-2/ByteLevel printable ASCII mapping (0x21..0x7E map to themselves; space 0x20 -> U+0120 "Ġ"; '\n' 0x0A -> U+010A "Ċ").
    int next_id = 0;
    auto add_vocab_entry = [&](const std::string& tok_json_escaped) {
        if (next_id > 0) vocab << ",";
        vocab << "\"" << tok_json_escaped << "\":" << next_id++;
    };
    for (int b = 0; b < 256; ++b) {
        if (b >= 33 && b <= 126) {
            std::string s;
            if (b == '"' || b == '\\') s.push_back('\\');
            s.push_back(static_cast<char>(b));
            add_vocab_entry(s);
        }
    }
    // Map remaining bytes (0..32, 127..255) to ByteLevel codepoints U+0100 + n (encoded as UTF-8 \u01XX).
    int n_extra = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            if (b > 126) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x", b);
                add_vocab_entry(buf);
            }
        } else {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\\u%04x", 256 + n_extra++);
            add_vocab_entry(buf);
        }
    }
    vocab << "}";

    std::ofstream tf(tmp_dir / "tokenizer.json");
    tf << "{\n"
       << "  \"version\": \"1.0\",\n"
       << "  \"added_tokens\": [\n"
       << "    {\"id\": 124894, \"content\": \"<|startoftext|>\", \"special\": true},\n"
       << "    {\"id\": 124899, \"content\": \"<|im_start|>\", \"special\": true},\n"
       << "    {\"id\": 124900, \"content\": \"<|im_end|>\", \"special\": true},\n"
       << "    {\"id\": 124901, \"content\": \"<think>\", \"special\": false},\n"
       << "    {\"id\": 124902, \"content\": \"</think>\", \"special\": false},\n"
       << "    {\"id\": 125017, \"content\": \"<tools>\", \"special\": false},\n"
       << "    {\"id\": 125018, \"content\": \"</tools>\", \"special\": false},\n"
       << "    {\"id\": 125019, \"content\": \"<tool_call>\", \"special\": false},\n"
       << "    {\"id\": 125020, \"content\": \"</tool_call>\", \"special\": false},\n"
       << "    {\"id\": 125021, \"content\": \"<function=\", \"special\": false},\n"
       << "    {\"id\": 125022, \"content\": \"</function>\", \"special\": false},\n"
       << "    {\"id\": 125023, \"content\": \"<parameter=\", \"special\": false},\n"
       << "    {\"id\": 125024, \"content\": \"</parameter>\", \"special\": false},\n"
       << "    {\"id\": 125025, \"content\": \"<tool_response>\", \"special\": false},\n"
       << "    {\"id\": 125026, \"content\": \"</tool_response>\", \"special\": false}\n"
       << "  ],\n"
       << "  \"normalizer\": null,\n"
       << "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false},\n"
       << "  \"model\": {\"type\": \"BPE\", \"vocab\": " << vocab.str() << ", \"merges\": []}\n"
       << "}\n";
    tf.close();

    mi::Tokenizer tok;
    tok.load(tmp_dir.string(), "lfm3");

    // 1. Single-turn prompt with thinking ON vs OFF + system + tool schema unwrapping.
    std::vector<mi::ChatMessage> msgs = {
        {"system", "  Be concise.  ", {}, {}, {}, {}, {}},
        {"user", "  Hi  ", {}, {}, {}, {}, {}},
    };
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","description":"Weather","defer_loading":false,"parameters":{"type":"object"}}})",
        R"({"type":"function","defer_loading":true,"function":{"name":"hidden_tool"}})"
    };

    size_t sys_len = 0;
    const std::vector<int> ids_think = tok.encode_chat_template(msgs, true, "high", tools, &sys_len);
    const std::vector<int> ids_nothink = tok.encode_chat_template(msgs, true, "none", tools);

    check(!ids_think.empty() && ids_think.front() == 124894, "lfm3_chat_starts_with_bos");
    check(ids_think.back() == 124901, "lfm3_chat_thinking_on_ends_with_open_think");
    check(ids_nothink.size() == ids_think.size() + 1u &&
          ids_nothink[ids_nothink.size() - 2] == 124901 &&
          ids_nothink.back() == 124902,
          "lfm3_chat_thinking_off_ends_with_empty_think");
    check(sys_len > 1u && sys_len < ids_think.size(), "lfm3_chat_system_prefix_len");

    const std::string decoded = tok.decode(ids_think, /*skip_special=*/false);
    check(decoded.find("<|startoftext|><|im_start|>system\nBe concise.\n\n<tools>\n") == 0,
          "lfm3_chat_system_and_tools_header");
    check(decoded.find("\"name\": \"get_weather\"") != std::string::npos &&
          decoded.find("defer_loading") == std::string::npos &&
          decoded.find("hidden_tool") == std::string::npos,
          "lfm3_chat_tool_unwrap_and_defer_filter");
    check(decoded.find("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>") != std::string::npos,
          "lfm3_chat_user_and_gen_prompt");

    // 2. Multi-turn: assistant reasoning stripped before last user, preserved after last user,
    //    XML tool calls & merged tool responses, and cached == uncached prefix parity.
    mi::ChatMessage asst1;
    asst1.role = "assistant";
    asst1.reasoning_content = "secret old thought";
    asst1.content = "Checking.";
    asst1.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Paris","days":3})"});
    mi::ChatMessage tool1a;
    tool1a.role = "tool";
    tool1a.tool_call_id = "call_1";
    tool1a.content = "partA";
    mi::ChatMessage tool1b;
    tool1b.role = "tool";
    tool1b.tool_call_id = "call_1";
    tool1b.content = "partB";
    mi::ChatMessage asst2;
    asst2.role = "assistant";
    asst2.reasoning_content = "fresh thought";
    asst2.content = "Sunny.";

    std::vector<mi::ChatMessage> turn1 = {msgs[0], msgs[1], asst1, tool1a, tool1b, asst2};
    std::vector<mi::Tokenizer::PrefixCacheEntry> pcache;
    uint64_t ptick = 0;
    const std::vector<int> t1_cached = tok.encode_chat_template_cached(
        turn1, true, "high", tools, nullptr, false, nullptr, {}, pcache, ptick, 4);
    const std::vector<int> t1_plain = tok.encode_chat_template(turn1, true, "high", tools);
    check(t1_cached == t1_plain, "lfm3_chat_turn1_cached_parity");
    const std::string t1_str = tok.decode(t1_plain, false);
    check(t1_str.find("<think>secret old thought</think>Checking.<tool_call>\n<function=get_weather>\n"
                      "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
                      "</function>\n</tool_call><|im_end|>\n") != std::string::npos,
          "lfm3_chat_keep_thinking_and_tool_call_format");
    check(t1_str.find("<|im_start|>tool\n<tool_response>\npartA\npartB\n</tool_response><|im_end|>\n") != std::string::npos,
          "lfm3_chat_merged_same_id_tool_response");

    // Append a new user turn -> previous assistant thinking MUST be stripped, and cached == uncached!
    std::vector<mi::ChatMessage> turn2 = turn1;
    turn2.push_back({"user", "Thanks", {}, {}, {}, {}, {}});
    const std::vector<int> t2_cached = tok.encode_chat_template_cached(
        turn2, true, "high", tools, nullptr, false, nullptr, {}, pcache, ptick, 4);
    const std::vector<int> t2_plain = tok.encode_chat_template(turn2, true, "high", tools);
    check(t2_cached == t2_plain, "lfm3_chat_turn2_cached_parity_after_think_strip");
    const std::string t2_str = tok.decode(t2_plain, false);
    check(t2_str.find("secret old thought") == std::string::npos &&
          t2_str.find("fresh thought") == std::string::npos &&
          t2_str.find("<think></think>Sunny.<|im_end|>\n") != std::string::npos,
          "lfm3_chat_strips_historical_thinking_after_new_user");

    // 3. OutputFsm parses LFM3 reasoning + content + tool_call stream seamlessly.
    mi::text::OutputFsmConfig fcfg{};
    fcfg.start_in_reasoning = true;
    fcfg.parse_think_tags = true;
    fcfg.parse_think_open = false;
    fcfg.parse_tool_calls = true;
    fcfg.strip_post_think_newlines = true;
    mi::text::OutputFsm fsm(fcfg);
    std::vector<mi::text::OutputEvent> evs;
    fsm.feed("plan step</think>Hello!<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", evs);
    fsm.flush(evs);
    std::string r_acc, c_acc, tc_acc;
    for (const auto& e : evs) {
        if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) r_acc += e.text;
        else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) c_acc += e.text;
        else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) tc_acc += e.text;
    }
    check(r_acc == "plan step" && c_acc == "Hello!" && tc_acc.find("<function=get_weather>") != std::string::npos,
          "lfm3_output_fsm_reasoning_content_toolcall");

    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_fc_registry_unique();
    test_philox53_bounds_and_determinism();
    test_canot2_analytical_exactness();
    test_kh_and_reversible_penalties();
    test_mach_vm_telemetry();
    test_streaming_micache_hasher_and_governor();
    test_state_bank_and_ane_policy();
    test_phase3_spec_and_verify_arena();
    test_phase5_output_fsm_and_runtime_config();
    test_32slab_mask_invariant();
    test_wave5a_state_radix_and_io();
    test_wave8a_pure_cpp_text_and_fsm();
    test_wave8b_pure_cpp_http_keepalive_and_tool_choice();
    test_lfm3_chat_template_and_fsm();
    std::printf("test_v2_invariants: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
