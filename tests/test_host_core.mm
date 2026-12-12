// CPU tests for the sampler, json.hpp, RadixKvPool, SuffixCache and the draft-tree planner.
// Built by CMake and run by ctest. It needs no test framework, model weights or GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "json.hpp"
#include "model_spec.hpp"
#include "qwen4_hc_dispatch.hpp"
#include "radix_kv.hpp"
#include "sampler.hpp"
#include "suffix_cache.hpp"
#include "wide_dag.hpp"

using namespace mi;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                               \
            return false;                                                              \
        }                                                                              \
    } while (0)

struct TestResult {
    const char* name;
    bool ok;
    double ms;
};

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Builds logits whose softmax at T = 1.0 equals `probs`.
std::vector<float> probs_to_logits(const std::vector<double>& probs) {
    std::vector<float> lg(probs.size(), -1e9f);
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            lg[i] = static_cast<float>(std::log(probs[i]));
        }
    }
    return lg;
}

// Samples an index from the discrete distribution `probs`.
int sample_discrete(const std::vector<double>& probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r = u01(rng);
    double acc = 0.0;
    int last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0) continue;
        last = static_cast<int>(i);
        acc += probs[i];
        if (r <= acc) return last;
    }
    return last;
}

// Computes Pearson chi-squared and total variation distance of `counts` against the expected `p`.
void compute_chi2_tv(const std::vector<uint64_t>& counts, const std::vector<double>& p,
                     uint64_t N, double& out_chi2, double& out_tv) {
    out_chi2 = 0.0;
    out_tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double obs = static_cast<double>(counts[i]);
        const double exp_c = static_cast<double>(N) * p[i];
        if (exp_c > 0.0) {
            const double diff = obs - exp_c;
            out_chi2 += (diff * diff) / exp_c;
        }
        out_tv += 0.5 * std::fabs(obs / static_cast<double>(N) - p[i]);
    }
}

// ============================================================================
// Sampler: Monte Carlo tests that the emitted distribution equals the target
// ============================================================================

bool test_sampler_khk_lossless() {
    const std::vector<double> p = {0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02};
    const std::vector<double> q = {0.15, 0.35, 0.10, 0.18, 0.05, 0.09, 0.05, 0.03};
    const int V = static_cast<int>(p.size());
    const std::vector<float> logits = probs_to_logits(p);

    SamplerConfig scfg{};
    scfg.temperature = 1.0f;
    scfg.top_k = 0;
    scfg.top_p = 1.0f;
    scfg.seed = 1337;
    Sampler sampler(scfg);
    std::mt19937_64 draft_rng(424242);

    const uint64_t N = 200000;
    for (int width_k : {2, 3}) {
        std::vector<uint64_t> counts(V, 0);
        uint64_t accepted = 0;

        // Expected KH-K acceptance: S holds the top K-1 modes of q; tokens outside S couple against q / (1 - q(S)).
        std::vector<int> q_order(V);
        std::iota(q_order.begin(), q_order.end(), 0);
        std::sort(q_order.begin(), q_order.end(), [&](int a, int b) { return q[a] > q[b]; });
        std::vector<bool> in_s(V, false);
        double q_s = 0.0;
        for (int i = 0; i < width_k - 1; ++i) {
            in_s[q_order[i]] = true;
            q_s += q[q_order[i]];
        }
        double theo_acc = 0.0;
        for (int v = 0; v < V; ++v) {
            if (in_s[v]) theo_acc += p[v];
            else theo_acc += std::min(p[v], q[v] / (1.0 - q_s));
        }

        for (uint64_t t = 0; t < N; ++t) {
            const int x0 = sample_discrete(q, draft_rng);
            DraftDist dd{};
            dd.count = static_cast<uint32_t>(V);
            dd.sampled_id = static_cast<uint32_t>(x0);
            dd.sampled_q = static_cast<float>(q[x0]);
            dd.q_top1 = static_cast<float>(q[q_order[0]]);
            for (int i = 0; i < V; ++i) {
                dd.cands[i] = LogitCand{static_cast<float>(q[i]), static_cast<uint32_t>(i)};
            }

            int det_toks[8]{};
            int n_det = 0;
            int stoch_tok = -1;
            float stoch_q = 0.0f;
            bool reused = false;
            sampler.prepare_kh_proposals(dd, width_k, nullptr, 0, det_toks, n_det, stoch_tok, stoch_q, reused);

            int child_toks[8]{};
            int n_ch = 0;
            child_toks[n_ch++] = stoch_tok;
            for (int i = 0; i < n_det; ++i) child_toks[n_ch++] = det_toks[i];

            int chosen = -1;
            const int emit = sampler.verify_tree_node_kantorovich(
                nullptr, 0, 0, logits.data(), V, child_toks, n_ch, &dd, chosen);
            CHECK(emit >= 0 && emit < V, "KH-%d emitted out-of-range token %d", width_k, emit);
            counts[emit]++;
            if (chosen >= 0) accepted++;
        }

        double chi2 = 0.0, tv = 0.0;
        compute_chi2_tv(counts, p, N, chi2, tv);
        const double emp_acc = static_cast<double>(accepted) / static_cast<double>(N);
        std::printf("    KH-%d (N=%llu): chi2=%.2f (df=7), TV=%.5f, acc=%.4f (theo=%.4f)\n",
                    width_k, static_cast<unsigned long long>(N), chi2, tv, emp_acc, theo_acc);
        CHECK(chi2 < 28.0, "KH-%d failed chi2=%.2f (expected <28 for df=7)", width_k, chi2);
        CHECK(tv < 0.005, "KH-%d TV=%.5f too large", width_k, tv);
        CHECK(std::fabs(emp_acc - theo_acc) < 0.006,
              "KH-%d acceptance mismatch: emp=%.4f vs theo=%.4f", width_k, emp_acc, theo_acc);
    }
    return true;
}

bool test_q_le_zero_fallback_lossless() {
    // The draft reports q = 0 for its sampled token 0 (the second block uses NaN and a negative value), while the
    // target has p(0) = 0.15. A non-positive q must not force acceptance: the output must still follow p.
    const std::vector<double> p = {0.15, 0.35, 0.30, 0.20};
    const int V = static_cast<int>(p.size());
    const std::vector<float> logits = probs_to_logits(p);

    SamplerConfig scfg{};
    scfg.temperature = 1.0f;
    scfg.top_k = 0;
    scfg.top_p = 1.0f;
    scfg.seed = 7777;
    Sampler sampler(scfg);

    DraftDist dd{};
    dd.count = 3;
    dd.sampled_id = 0;
    dd.sampled_q = 0.0f; // invalid: zero q for sampled_id
    dd.cands[0] = LogitCand{0.0f, 0};
    dd.cands[1] = LogitCand{0.6f, 1};
    dd.cands[2] = LogitCand{0.4f, 2};

    const uint64_t N = 200000;
    // sample_or_accept_draft_dist with q = 0.
    {
        std::vector<uint64_t> counts(V, 0);
        for (uint64_t t = 0; t < N; ++t) {
            bool acc = false;
            const int tok = sampler.sample_or_accept_draft_dist(
                nullptr, 0, 0, logits.data(), V, 0, &dd, acc);
            CHECK(tok >= 0 && tok < V, "invalid tok %d", tok);
            counts[tok]++;
        }
        double chi2 = 0.0, tv = 0.0;
        compute_chi2_tv(counts, p, N, chi2, tv);
        std::printf("    q<=0 fallback (sample_or_accept, N=%llu): chi2=%.2f (df=3), TV=%.5f, emp_p0=%.4f (true=0.1500)\n",
                    static_cast<unsigned long long>(N), chi2, tv,
                    static_cast<double>(counts[0]) / static_cast<double>(N));
        CHECK(chi2 < 20.0, "q<=0 sample_or_accept biased: chi2=%.2f", chi2);
        CHECK(tv < 0.005, "q<=0 sample_or_accept TV=%.5f", tv);
    }

    // verify_tree_node_dist with a NaN sampled_q and a negative candidate value.
    {
        DraftDist dd_nan = dd;
        dd_nan.sampled_q = std::numeric_limits<float>::quiet_NaN();
        dd_nan.cands[0] = LogitCand{-0.5f, 0};
        std::vector<uint64_t> counts(V, 0);
        const int child_toks[2] = {0, 1};
        for (uint64_t t = 0; t < N; ++t) {
            int chosen = -1;
            const int tok = sampler.verify_tree_node_dist(
                nullptr, 0, 0, logits.data(), V, child_toks, 2, &dd_nan, chosen);
            CHECK(tok >= 0 && tok < V, "invalid tok %d", tok);
            counts[tok]++;
        }
        double chi2 = 0.0, tv = 0.0;
        compute_chi2_tv(counts, p, N, chi2, tv);
        std::printf("    q<=0/NaN fallback (verify_tree_node_dist, N=%llu): chi2=%.2f (df=3), TV=%.5f\n",
                    static_cast<unsigned long long>(N), chi2, tv);
        CHECK(chi2 < 20.0, "q<=0 verify_tree_node_dist biased: chi2=%.2f", chi2);
        CHECK(tv < 0.005, "q<=0 verify_tree_node_dist TV=%.5f", tv);
    }
    return true;
}

bool test_draft_dist_lookup_duplicate_merge() {
    // Covers the hash lookup (count > 12 && target_keep > 16) and the linear lookup (otherwise). Token 0 is split
    // across two entries (0.30 + 0.30 = 0.60) and also has a NaN and a negative entry, which must be ignored.
    SamplerConfig scfg{};
    scfg.temperature = 1.0f;
    scfg.top_k = 0;
    scfg.top_p = 1.0f;
    scfg.seed = 8888;
    Sampler sampler(scfg);
    std::mt19937_64 draft_rng(55555);

    const uint64_t N = 150000;
    for (int V : {8, 24}) {
        // Target p and merged draft q over V tokens.
        std::vector<double> p(V, 0.0);
        std::vector<double> q(V, 0.0);
        p[0] = 0.25;
        q[0] = 0.60; // split into two 0.30 entries in the DraftDist
        const double p_rem = 0.75 / static_cast<double>(V - 1);
        const double q_rem = 0.40 / static_cast<double>(V - 1);
        for (int i = 1; i < V; ++i) {
            p[i] = p_rem;
            q[i] = q_rem;
        }
        const std::vector<float> logits = probs_to_logits(p);

        std::vector<uint64_t> counts(V, 0);
        for (uint64_t t = 0; t < N; ++t) {
            const int x0 = sample_discrete(q, draft_rng);
            DraftDist dd{};
            uint32_t c = 0;
            dd.cands[c++] = LogitCand{0.30f, 0u};
            dd.cands[c++] = LogitCand{std::numeric_limits<float>::quiet_NaN(), 0u};
            dd.cands[c++] = LogitCand{-0.25f, 0u};
            for (int i = 1; i < V; ++i) {
                dd.cands[c++] = LogitCand{static_cast<float>(q[i]), static_cast<uint32_t>(i)};
            }
            dd.cands[c++] = LogitCand{0.30f, 0u}; // second half of token 0's mass
            dd.count = c; // 11 (linear lookup, V = 8) or 27 (hash lookup, V = 24: count > 12 and keep > 16)
            dd.sampled_id = static_cast<uint32_t>(x0);
            dd.sampled_q = static_cast<float>(q[x0]);

            bool acc = false;
            const int tok = sampler.sample_or_accept_draft_dist(
                nullptr, 0, 0, logits.data(), V, x0, &dd, acc);
            CHECK(tok >= 0 && tok < V, "invalid tok %d", tok);
            counts[tok]++;
        }

        double chi2 = 0.0, tv = 0.0;
        compute_chi2_tv(counts, p, N, chi2, tv);
        const double chi2_lim = (V == 8) ? 28.0 : 52.0; // df = 7 or 23, p < 0.0005
        std::printf("    DraftDistLookup dup-merge (%s, V=%d, N=%llu): chi2=%.2f (df=%d), TV=%.5f, emp_p0=%.4f (true=0.2500)\n",
                    (V == 24) ? "hash" : "linear", V, static_cast<unsigned long long>(N),
                    chi2, V - 1, tv, static_cast<double>(counts[0]) / static_cast<double>(N));
        CHECK(chi2 < chi2_lim, "DraftDistLookup V=%d biased: chi2=%.2f (lim=%.1f)", V, chi2, chi2_lim);
        CHECK(tv < 0.006, "DraftDistLookup V=%d TV=%.5f too large", V, tv);
    }
    return true;
}

bool test_philox_u53_bounds() {
    const uint64_t N = 1000000;
    double sum = 0.0;
    double sum_sq = 0.0;
    double min_u = 1.0, max_u = 0.0;

    // Edge cases
    const uint32_t edge_toks[] = {0u, 1u, 0x7FFFFFFFu, 0xFFFFFFFFu};
    const uint64_t edge_pos[]  = {0ull, 1ull, 0xFFFFFFFFull, 0x100000000ull, UINT64_MAX};
    const uint64_t edge_seed[] = {0ull, 42ull, 0x9E3779B97F4A7C15ull, UINT64_MAX};
    for (uint32_t tk : edge_toks) {
        for (uint64_t sp : edge_pos) {
            for (uint64_t sd : edge_seed) {
                const double u = philox4x32_10_u53(tk, sp, sd);
                CHECK(u > 0.0 && u < 1.0, "edge philox u=%.17g out of (0,1)", u);
                const double g = philox_gumbel_clock(tk, sp, sd);
                CHECK(std::isfinite(g), "edge philox gumbel non-finite");
            }
        }
    }

    for (uint64_t i = 0; i < N; ++i) {
        const uint32_t tok = static_cast<uint32_t>(i * 2654435761ull);
        const uint64_t pos = i >> 4u;
        const uint64_t seed = 0xCAFEBABE12345678ull ^ (i & 7ull);
        const double u = philox4x32_10_u53(tok, pos, seed);
        CHECK(u > 0.0 && u < 1.0, "philox u=%.17g out of (0,1) at i=%llu", u, static_cast<unsigned long long>(i));
        min_u = std::min(min_u, u);
        max_u = std::max(max_u, u);
        sum += u;
        sum_sq += u * u;
    }
    const double mean = sum / static_cast<double>(N);
    const double var = sum_sq / static_cast<double>(N) - mean * mean;
    std::printf("    philox4x32_10_u53 (N=%llu): min=%.3e, max=%.17g (<1), mean=%.5f, var=%.5f\n",
                static_cast<unsigned long long>(N), min_u, max_u, mean, var);
    CHECK(max_u < 1.0, "max_u hit 1.0");
    CHECK(min_u > 0.0, "min_u hit 0.0");
    CHECK(std::fabs(mean - 0.5) < 0.003, "philox mean=%.5f drifted", mean);
    CHECK(std::fabs(var - (1.0 / 12.0)) < 0.003, "philox var=%.5f drifted", var);
    return true;
}

// ============================================================================
// json.hpp: parsing rules, limits and timing
// ============================================================================

bool test_json_regressions() {
    // A 1 MB string of 500k \n escapes must parse in under 50 ms. The limit catches a quadratic escape path.
    {
        constexpr size_t kEscapes = 500000;
        std::string src;
        src.reserve(kEscapes * 2 + 2);
        src.push_back('"');
        for (size_t i = 0; i < kEscapes; ++i) {
            src.push_back('\\');
            src.push_back('n');
        }
        src.push_back('"');

        auto t0 = std::chrono::steady_clock::now();
        Json j = parse_json(src);
        double ms = elapsed_ms(t0);
        std::printf("    json 1 MiB (500k \\n escapes) parse: %.2f ms\n", ms);
        CHECK(j.is_string(), "parsed value is not string");
        CHECK(j.as_string().size() == kEscapes, "decoded len=%zu != %zu", j.as_string().size(), kEscapes);
        CHECK(j.as_string()[0] == '\n' && j.as_string()[kEscapes - 1] == '\n', "wrong decoded char");
        CHECK(ms < 50.0, "json 500k escape parse took %.2f ms (>= 50 ms, O(N^2) regression!)", ms);
    }

    // Escaped quotes mixed with \n escapes: an escaped quote must not end the string.
    {
        std::string src = "\"a\\nb\\\"c\\nd\\\"e\\nf\"";
        Json j = parse_json(src);
        CHECK(j.is_string() && j.as_string() == "a\nb\"c\nd\"e\nf", "escaped quote+newline mismatch");
    }

    // A 20k-element array must dump in under 20 ms.
    {
        Json::Array arr;
        arr.reserve(20000);
        for (int i = 0; i < 20000; ++i) {
            arr.emplace_back("entry_" + std::to_string(i) + "_val\n\"ok\"");
        }
        Json j(std::move(arr));
        auto t0 = std::chrono::steady_clock::now();
        std::string dumped = j.dump();
        double ms = elapsed_ms(t0);
        std::printf("    json 20k-elem array dump (%zu bytes): %.2f ms\n", dumped.size(), ms);
        CHECK(dumped.size() > 200000, "unexpected small dump");
        CHECK(ms < 20.0, "json 20k array dump took %.2f ms (>= 20 ms!)", ms);
    }

    // Numbers that overflow to infinity are rejected.
    {
        const char* bad_nums[] = {
            "1e400",
            "-1e400",
            "1.7976931348623159e309",
        };
        for (const char* s : bad_nums) {
            bool threw = false;
            try {
                (void)parse_json(s);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw, "json failed to reject non-finite overflow: %s", s);
        }
        // A 400-digit integer overflows both int64 and double and must throw.
        std::string huge_int(400, '9');
        bool threw = false;
        try {
            (void)parse_json(huge_int);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "json failed to reject 400-digit non-finite integer overflow");

        // A finite double near the maximum must parse.
        Json ok = parse_json("1e308");
        CHECK(ok.is_double() && std::isfinite(ok.as_double()), "valid 1e308 rejected");
    }

    // RFC 8259 string rules (control characters below 0x20, invalid escapes), the max_values cap and the spaced dump.
    {
        auto expect_throw = [](std::string_view src, size_t max_vals = JsonParser::DEFAULT_MAX_VALUES) -> bool {
            try {
                (void)parse_json(src, max_vals);
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        // Unescaped control characters below 0x20, in strings without and with escapes.
        CHECK(expect_throw(std::string_view("\"a\x01""b\"", 5)), "unescaped 0x01 in fast-path string not rejected");
        CHECK(expect_throw("\"a\nb\""), "unescaped newline in fast-path string not rejected");
        CHECK(expect_throw(std::string_view("\"a\\nb\x07""c\"", 8)), "unescaped 0x07 in escaped string not rejected");
        CHECK(expect_throw(std::string_view("\"a\0b\"", 5)), "unescaped NUL in string not rejected");
        // Invalid backslash escapes
        CHECK(expect_throw("\"\\a\""), "invalid escape \\a not rejected");
        CHECK(expect_throw("\"\\x41\""), "invalid escape \\x not rejected");
        // max_values caps the number of parsed values.
        CHECK(expect_throw("[0,0,0,0,0]", 4u), "MAX_VALUES cap did not reject 6-node array when max_values=4");
        Json ok_cap = parse_json("[0,0,0]", 4u); // 1 array + 3 ints = 4 values
        CHECK(ok_cap.is_array() && ok_cap.as_array().size() == 3u, "exact MAX_VALUES boundary failed");
        // The spaced dump uses ", " and ": " separators, as the Jinja tojson filter does.
        Json obj = parse_json(R"({"a":1,"b":[2,3],"c":"hi"})");
        CHECK(obj.dump(false, true) == R"({"a": 1, "b": [2, 3], "c": "hi"})",
              "spaced dump mismatch: %s", obj.dump(false, true).c_str());
    }
    return true;
}

// ============================================================================
// RadixKvPool
// ============================================================================

bool test_radix_kv_pool_regressions() {
    auto check_pool_invariants = [](const RadixKvPool& pool) -> bool {
        return (pool.live_pages() + pool.free_pages() == pool.total_pages());
    };

    // Allocation takes the lowest slab first, and empty trailing slabs are trimmed.
    {
        RadixKvPool pool;
        auto allow_all = [](uint32_t, uint32_t) { return true; };
        pool.register_slab(0u, RadixKvPool::SLAB_SCHEDULE[0]); // 32 pages

        std::vector<uint32_t> allocs;
        for (int i = 0; i < 70; ++i) {
            uint32_t sl = pool.alloc_page(allow_all);
            CHECK(sl != RadixKvPool::INVALID_SLOT, "alloc_page failed at %d", i);
            allocs.push_back(sl);
        }
        CHECK(pool.num_slabs() == 3u, "expected 3 slabs (32+32+64), got %u", pool.num_slabs());
        CHECK(check_pool_invariants(pool), "pool invariant broken after 70 allocs");

        // Release pages 0..9 of slab 0 and every live page of slab 2 (allocations 64..69).
        for (int i = 0; i < 10; ++i) pool.release(allocs[i]);
        for (int i = 64; i < 70; ++i) pool.release(allocs[i]);
        CHECK(pool.slab_live_count(2u) == 0u, "slab 2 should be empty");

        // The next 10 allocations must come from slab 0, the lowest slab with free pages.
        for (int i = 0; i < 10; ++i) {
            uint32_t sl = pool.alloc_page(allow_all);
            CHECK(pool.page(sl).slab_idx == 0u,
                  "expected lowest-slab-first slab 0, got slab %u", pool.page(sl).slab_idx);
            allocs[i] = sl;
        }
        CHECK(pool.slab_live_count(2u) == 0u, "slab 2 must remain empty during slab 0 reuse");

        // Trimming drops the empty trailing slab: 3 -> 2.
        CHECK(pool.trim_trailing_empty_slabs(1u) == 2u, "expected trim to 2 slabs");
        CHECK(pool.num_slabs() == 2u, "num_slabs=%u != 2", pool.num_slabs());
        CHECK(check_pool_invariants(pool), "pool invariant broken after trim 3->2");

        // Release the slab 1 pages (32..63) and trim 2 -> 1.
        for (int i = 32; i < 64; ++i) pool.release(allocs[i]);
        CHECK(pool.trim_trailing_empty_slabs(1u) == 1u, "expected trim to 1 slab");
        CHECK(check_pool_invariants(pool), "pool invariant broken after trim 2->1");
    }

    // A COW source page stays retained until the copy is finished or rolled back.
    {
        RadixKvPool pool;
        auto allow_all = [](uint32_t, uint32_t) { return true; };
        pool.register_slab(0u, 32u);

        std::vector<uint32_t> seq_a;
        std::vector<RadixKvPool::CowCopyOp> cow_ops;
        CHECK(pool.ensure_writable_range(seq_a, 0, 45, cow_ops, allow_all), "initial range failed");
        CHECK(cow_ops.empty() && seq_a.size() == 2u, "expected 2 pages, 0 COW ops");
        std::vector<int> dummy_toks(45, 7);
        pool.commit_tokens(seq_a, 0, dummy_toks.data(), 45, 0, 0ull);
        CHECK(pool.page(seq_a[0]).sealed && pool.page(seq_a[1]).filled == 13u, "commit state wrong");

        // Snapshot seq_b shares both pages, so refcnt == 2.
        std::vector<uint32_t> seq_b = seq_a;
        pool.retain_pages(seq_b);
        const uint32_t orig_p1 = seq_a[1];
        CHECK(pool.page(orig_p1).refcnt == 2u, "expected refcnt=2");

        // Appending at position 45 triggers a COW of the shared partial page 1.
        CHECK(pool.ensure_writable_range(seq_a, 45, 10, cow_ops, allow_all), "COW ensure failed");
        CHECK(cow_ops.size() == 1u, "expected 1 COW op");
        const uint32_t dst_p1 = cow_ops[0].dst_slot;
        CHECK(cow_ops[0].src_slot == orig_p1 && seq_a[1] == dst_p1, "COW slot wiring mismatch");
        CHECK(pool.page(orig_p1).refcnt == 2u, "src_slot not retained before GPU copy");

        // Evict seq_b while the GPU copy is still pending: orig_p1 must stay alive with refcnt == 1.
        pool.release_pages(seq_b);
        CHECK(pool.page(orig_p1).refcnt == 1u && !pool.page(orig_p1).in_free,
              "COW source page freed prematurely before finish_cow_ops");

        // Rollback restores seq_a[1] = orig_p1 and frees dst_p1.
        pool.rollback_cow_ops(seq_a, cow_ops);
        CHECK(cow_ops.empty(), "cow_ops not cleared on rollback");
        CHECK(seq_a[1] == orig_p1, "seq_a[1] not restored on rollback");
        CHECK(pool.page(orig_p1).refcnt == 1u, "orig_p1 refcnt wrong after rollback");
        CHECK(pool.page(dst_p1).refcnt == 0u && pool.page(dst_p1).in_free, "dst_p1 leaked on rollback");
        CHECK(check_pool_invariants(pool), "pool invariant broken after rollback");

        // Share again with seq_c, trigger a COW, evict seq_c, then finish_cow_ops: orig_p1 is freed.
        std::vector<uint32_t> seq_c = seq_a;
        pool.retain_pages(seq_c);
        CHECK(pool.ensure_writable_range(seq_a, 45, 10, cow_ops, allow_all), "COW2 failed");
        CHECK(cow_ops.size() == 1u && pool.page(orig_p1).refcnt == 2u, "COW2 retain wrong");
        pool.release_pages(seq_c);
        CHECK(pool.page(orig_p1).refcnt == 1u, "orig_p1 freed early in COW2");
        pool.finish_cow_ops(cow_ops);
        CHECK(cow_ops.empty(), "cow_ops not cleared on finish");
        CHECK(pool.page(orig_p1).refcnt == 0u && pool.page(orig_p1).in_free, "orig_p1 leaked on finish");
        CHECK(check_pool_invariants(pool), "pool invariant broken after finish_cow_ops");
    }

    // ensure_writable_range leaves the pool unchanged when the slab callback returns false or throws.
    {
        RadixKvPool pool;
        pool.register_slab(0u, 32u); // 32 pages = 1024 tokens
        std::vector<uint32_t> seq;
        std::vector<RadixKvPool::CowCopyOp> cow_ops;
        auto allow_all = [](uint32_t, uint32_t) { return true; };
        CHECK(pool.ensure_writable_range(seq, 0, 1024, cow_ops, allow_all), "fill slab 0 failed");
        const uint32_t live_before = pool.live_pages();
        const size_t seq_sz_before = seq.size();

        // The callback allows slab 1 (32 pages) and fails on slab 2, as a failed Metal allocation would.
        auto fail_on_slab2 = [](uint32_t s_idx, uint32_t) -> bool { return s_idx < 2u; };
        bool ok = pool.ensure_writable_range(seq, 1024, 1500, cow_ops, fail_on_slab2);
        CHECK(!ok, "expected failure when slab 2 fails");
        CHECK(pool.live_pages() == live_before, "leaked pages on slab alloc failure: %u vs %u",
              pool.live_pages(), live_before);
        CHECK(seq.size() == seq_sz_before && cow_ops.empty(), "seq_pages/cow_ops mutated on failure");
        CHECK(check_pool_invariants(pool), "pool invariant broken after return-false rollback");

        // The callback throws on slab 2: AllocRollbackGuard must free the slab 1 pages.
        auto throw_on_slab2 = [](uint32_t s_idx, uint32_t) -> bool {
            if (s_idx >= 2u) throw std::runtime_error("simulated Metal OOM");
            return true;
        };
        bool caught = false;
        try {
            (void)pool.ensure_writable_range(seq, 1024, 1500, cow_ops, throw_on_slab2);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught, "expected exception propagation");
        CHECK(pool.live_pages() == live_before, "leaked pages on throwing alloc_cb: %u vs %u",
              pool.live_pages(), live_before);
        CHECK(seq.size() == seq_sz_before && cow_ops.empty(), "seq_pages mutated on exception");
        CHECK(check_pool_invariants(pool), "pool invariant broken after throw rollback");
    }
    return true;
}

// ============================================================================
// SuffixCache
// ============================================================================

bool test_suffix_cache_regressions() {
    // A long repo match that beats a short session match for the same next token must report
    // `from_session == false`.
    {
        SuffixCache sc;
        // Session: a 3-token match [10, 20, 30] followed by [99, 500, 501].
        const int sess_toks[] = {1, 2, 10, 20, 30, 99, 500, 501};
        sc.push_session_tokens(sess_toks, 8);
        sc.begin_turn();
        // Repo: an 8-token match [5, 6, 7, 8, 9, 10, 20, 30] followed by [99, 600, 601, 602, 603].
        const int repo_toks[] = {5, 6, 7, 8, 9, 10, 20, 30, 99, 600, 601, 602, 603};
        sc.add_repo_doc(repo_toks, 13);

        const std::vector<int> hist = {5, 6, 7, 8, 9, 10, 20};
        SuffixResult sr = sc.lookup(hist, 30, -1, 16);
        CHECK(sr.n_branches >= 1, "expected suffix hit");
        CHECK(sr.b[0].match_len == 8, "expected repo match_len=8, got %d", sr.b[0].match_len);
        CHECK(sr.b[0].cont[0] == 99 && sr.b[0].cont[1] == 600, "wrong continuation");
        CHECK(sr.b[0].from_session == false,
              "from_session leaked true from losing session trigram onto winning repo best_pos");
    }

    // A repeat that is not periodic must not be extrapolated into a loop.
    {
        SuffixCache sc;
        // [100, 101, 102] occurs twice, 5 positions apart, with other tokens between: not periodic.
        const int toks[] = {42, 43, 100, 101, 102, 200, 201, 100, 101};
        sc.push_session_tokens(toks, 9);
        const std::vector<int> hist(toks, toks + 9);
        SuffixResult sr = sc.lookup(hist, 102, -1, 128);
        CHECK(sr.n_branches >= 1, "expected match");
        CHECK(sr.b[0].cont_len < 16,
              "non-periodic repeat fabricated periodic loop of cont_len=%d", sr.b[0].cont_len);

        // A tail with period 3, [10, 20, 30] repeated, is extrapolated.
        SuffixCache sc_per;
        const int ptoks[] = {10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20};
        sc_per.push_session_tokens(ptoks, 11);
        const std::vector<int> phist(ptoks, ptoks + 11);
        SuffixResult sr_per = sc_per.lookup(phist, 30, -1, 64);
        CHECK(sr_per.n_branches >= 1 && sr_per.b[0].cont_len >= 18,
              "true periodic loop failed to extrapolate: cont_len=%d", sr_per.b[0].cont_len);
    }

    // `ingest_restored_prefix` skips the 4096-token blocks of a growing prefix that are already indexed.
    {
        SuffixCache sc;
        std::vector<int> p(20000);
        for (int i = 0; i < 20000; ++i) p[i] = 100 + (i % 5000);

        CHECK(sc.ingest_restored_prefix(p.data(), 10000), "first ingest should add tokens");
        const size_t n1 = sc.session_token_count();
        CHECK(n1 == 10000, "n1=%zu != 10000", n1);

        // Grow to 14,000: the first 2 blocks (8,192 tokens) are already indexed.
        CHECK(sc.ingest_restored_prefix(p.data(), 14000), "grow 14k should add delta");
        const size_t n2 = sc.session_token_count();
        CHECK(n2 < 16500, "14k growing prefix duplicated old blocks! n2=%zu", n2);

        // Grow to 18,000: the first 3 blocks (12,288 tokens) are already indexed.
        CHECK(sc.ingest_restored_prefix(p.data(), 18000), "grow 18k should add delta");
        const size_t n3 = sc.session_token_count();
        CHECK(n3 < 23000, "18k growing prefix duplicated old blocks! n3=%zu", n3);

        // Replaying the same 18,000 tokens adds nothing.
        CHECK(!sc.ingest_restored_prefix(p.data(), 18000), "duplicate exact prefix not skipped");
        CHECK(sc.session_token_count() == n3, "duplicate exact prefix grew arena");
        std::printf("    SuffixCache growing prefix dedup: 10k->%zu, +14k->%zu, +18k->%zu (vs 42k naive)\n",
                    n1, n2, n3);
    }
    return true;
}

// ============================================================================
// BetaGeomHazardEstimator and SubmodularTreeDP
// ============================================================================

bool test_hazard_and_dp_regressions() {
    // Right-censoring: a fully accepted span of n tokens counts n trials, not n + 1.
    {
        BetaGeomHazardEstimator::Config cfg{};
        cfg.init_fails = 0.0f;
        cfg.init_trials = 100.0f;
        cfg.decay = 0.999999f; // decay >= 0.99 is a per-token decay, clamped to 0.9999
        cfg.min_trials = 10.0f;

        BetaGeomHazardEstimator est_cens(cfg);
        est_cens.observe(7, 7); // full accept: 0 fails, 7 trials (not 8)
        const float expected_cens_t = 100.0f * std::pow(0.9999f, 7.0f) + 7.0f;
        CHECK(std::fabs(est_cens.fails() - 0.0f) < 1e-5f, "censored fails=%f != 0", est_cens.fails());
        CHECK(std::fabs(est_cens.trials() - expected_cens_t) < 0.05f,
              "censored trials=%.3f != %.3f (off-by-one acc+1 regression!)",
              est_cens.trials(), expected_cens_t);

        BetaGeomHazardEstimator est_miss(cfg);
        est_miss.observe(6, 7); // mismatch at pos 7: 1 fail, 7 trials (6 + 1)
        CHECK(std::fabs(est_miss.fails() - 1.0f) < 1e-5f, "miss fails=%f != 1", est_miss.fails());
        CHECK(std::fabs(est_miss.trials() - expected_cens_t) < 0.05f,
              "miss trials=%.3f != %.3f", est_miss.trials(), expected_cens_t);
    }

    // Per-token decay bounds the trial count on M = 128 rounds, and a max_hazard below 0.75 is raised to 0.75.
    {
        BetaGeomHazardEstimator::Config qcfg{};
        qcfg.init_fails = 1.0f;
        qcfg.init_trials = 40.0f;
        qcfg.decay = 0.90f; // below 0.99: a per-round decay, converted to per-token decay^(1/16)
        qcfg.min_trials = 20.0f;
        qcfg.lcb_z = 0.40f;
        qcfg.min_hazard = 0.002f;
        qcfg.max_hazard = 0.15f; // hazard_ucb() raises a cap below 0.75 to 0.75

        BetaGeomHazardEstimator est(qcfg);
        for (int i = 0; i < 20; ++i) est.observe(127, 127);
        const float peak_trials = est.trials();
        CHECK(peak_trials < 300.0f,
              "per-token decay failed: M=128 streak raised h_trials to %.1f", peak_trials);

        // Switch to dense edits. The trial count has settled near 224, so 5 misses must raise hazard_mean
        // above 0.020 and 8 misses above 0.032.
        for (int i = 0; i < 5; ++i) est.observe(2, 127);
        const float hm5 = est.hazard_mean();
        CHECK(hm5 > 0.020f,
              "estimator too sluggish after 5 edit misses: hm5=%.4f <= 0.020", hm5);
        for (int i = 0; i < 3; ++i) est.observe(2, 127);
        CHECK(est.hazard_mean() > 0.032f,
              "estimator too sluggish after 8 edit misses: hm8=%.4f <= 0.032", est.hazard_mean());

        // 200 one-token misses, about two decay half-lives: hazard_ucb must exceed 0.50, above the configured 0.15.
        for (int i = 0; i < 200; ++i) est.observe(0, 8);
        std::printf("    BetaGeomHazard: M128 peak_trials=%.1f, drought hazard_ucb=%.3f (p_step=%.3f)\n",
                    peak_trials, est.hazard_ucb(), est.step_survival_prob());
        CHECK(est.hazard_ucb() > 0.50f && est.step_survival_prob() < 0.50f,
              "hazard_ucb is floored at 0.15: ucb=%.3f", est.hazard_ucb());
    }

    // SubmodularTreeDP ignores NaN and infinite probabilities.
    {
        SubmodularTreeDP dp;
        dp.reset(10, 0);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();

        int32_t c1 = dp.add_candidate_joint(20, 0, 0.40, 0);
        CHECK(c1 == 1, "add valid cand failed");
        // Merging a NaN onto c1 must leave c1.joint_p at 0.40, not raise it to the parent's 1.0.
        int32_t c1m = dp.add_candidate_joint(20, 0, qnan, 1);
        CHECK(c1m == c1, "merge failed");
        CHECK(std::isfinite(dp.candidate(c1).joint_p) && std::fabs(dp.candidate(c1).joint_p - 0.40) < 1e-9,
              "NaN merge corrupted existing joint_p=%.6g (expected 0.40)", dp.candidate(c1).joint_p);

        // attach_branch must stop at the first NaN in step_probs and insert no node for it.
        const int btoks[4] = {30, 31, 32, 33};
        const float bprobs[4] = {0.5f, qnan, 0.9f, pinf};
        DpBranchSpec bspec{};
        bspec.toks = btoks;
        bspec.len = 4;
        bspec.step_probs = bprobs;
        bspec.branch_id = 2;
        dp.attach_branch(0, bspec);
        for (uint32_t i = 0; i < dp.num_candidates(); ++i) {
            CHECK(std::isfinite(dp.candidate(i).joint_p), "NaN/Inf candidate %u leaked into pool", i);
        }
        CHECK(dp.find_child(0, 30) > 0, "valid first token before NaN should exist");
        CHECK(dp.find_child(static_cast<int16_t>(dp.find_child(0, 30)), 31) < 0,
              "NaN token 31 should not be attached");

        // With fewer candidates than M_min, solve() must still fill best_expected_emit and best_tps.
        float T_ms[16];
        for (int m = 0; m < 16; ++m) T_ms[m] = 10.0f;
        DpSolveResult sol = dp.solve(T_ms, 8u, /*M_min=*/6u);
        CHECK(sol.best_m == dp.num_candidates() && sol.best_m == 3u, "expected 3 popped nodes, got %u", sol.best_m);
        CHECK(std::fabs(sol.best_expected_emit - 1.90) < 1e-6,
              "stale best_expected_emit=%.4f when count<M_min (expected 1.90)", sol.best_expected_emit);
        CHECK(sol.best_tps > 180.0, "stale best_tps=%.2f when count<M_min", sol.best_tps);
    }

    // build_dflash_kh_tree: a sibling as likely as the spine must not cost a node, and a NaN row must add none.
    {
        SamplerConfig scfg{};
        scfg.temperature = 1.0f;
        scfg.top_k = 0;
        scfg.top_p = 1.0f;
        scfg.seed = 42;
        Sampler sampler(scfg);

        // kh_tv_scale = 0.95 with q0 = q1 = 0.45 gives sibling s = 1 an unclamped weight above the spine's.
        // The spine node must still be popped first, so that all 8 planned nodes are materialized.
        float plan_probs[4][4] = {
            {0.45f, 0.45f, 0.06f, 0.04f},
            {0.45f, 0.45f, 0.06f, 0.04f},
            {0.45f, 0.45f, 0.06f, 0.04f},
            {0.45f, 0.45f, 0.06f, 0.04f},
        };
        DraftDist dd[4]{};
        for (int d = 0; d < 4; ++d) {
            dd[d].count = 4;
            dd[d].sampled_id = static_cast<uint32_t>(100 + d * 10 + 0);
            dd[d].sampled_q = 0.45f;
            dd[d].q_top1 = 0.45f;
            dd[d].cands[0] = LogitCand{0.45f, static_cast<uint32_t>(100 + d * 10 + 0)};
            dd[d].cands[1] = LogitCand{0.45f, static_cast<uint32_t>(100 + d * 10 + 1)};
            dd[d].cands[2] = LogitCand{0.06f, static_cast<uint32_t>(100 + d * 10 + 2)};
            dd[d].cands[3] = LogitCand{0.04f, static_cast<uint32_t>(100 + d * 10 + 3)};
        }
        float T_ms[9] = {0, 40, 40, 40, 40, 41, 41, 41, 41};
        auto no_bg = [](int, int, int, int*) { return 0; };

        SubmodularTreeDP dp;
        WideDag dag;
        DpSolveResult sol = dp.build_dflash_kh_tree<4>(
            dag, /*root_tok=*/1, /*base_pos=*/0, /*spine_len=*/4,
            plan_probs, T_ms, /*sampled=*/true, &sampler, dd, nullptr,
            no_bg, false, 0.868f, /*M_max=*/8u, /*M_min=*/4u, /*kh_tv_scale=*/0.95f);

        int root_children = 0;
        for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
            if (dag.parent[u] == 0) ++root_children;
        }
        CHECK(dag.n_nodes == 8u && sol.best_m == 8u,
              "build_dflash_kh_tree dropped node at c_tv=0.95: n_nodes=%u, sol.best_m=%u",
              dag.n_nodes, sol.best_m);
        CHECK(root_children >= 2, "expected >=2 children under root 0, got %d", root_children);
        CHECK(dag.recompute_topology(), "materialized WideDag topology invalid");

        // A NaN row at depth 0 must add no node beyond the root.
        float bad_probs[2][4] = {
            {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f},
            {0.9f, 0.1f, 0.0f, 0.0f},
        };
        WideDag dag_bad;
        DpSolveResult sol_bad = dp.build_dflash_kh_tree<4>(
            dag_bad, 1, 0, 2, bad_probs, T_ms, true, &sampler, dd, nullptr,
            no_bg, false, 0.868f, 8u, 1u, 0.45f);
        CHECK(dag_bad.n_nodes == 1u && sol_bad.best_m == 1u,
              "NaN/empty plan_probs[0] synthesized phantom nodes: n_nodes=%u", dag_bad.n_nodes);
    }
    return true;
}

bool test_sampler_hardening_regressions() {
    // Top-p with V = 248320 and top_p = 0.995: token 0 holds 0.993 and each of the 248319 tail tokens holds
    // 2.81895e-8. A float running sum stops growing at 0.993 and never reaches top_p, so the sum must be double.
    {
        constexpr int V = 248320;
        std::vector<float> logits(static_cast<size_t>(V), 0.0f);
        logits[0] = 17.377f;
        SamplerConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 0.995f;
        cfg.seed = 777;
        Sampler s(cfg);

        std::vector<int> ids;
        std::vector<double> probs;
        const size_t keep = s.extract_target_distribution(nullptr, 0, 0, logits.data(), V, ids, probs);
        // 0.993 + k * 2.81895e-8 >= 0.995 gives k of about 71,000, far below the full 248,320.
        CHECK(keep > 10000u && keep < 150000u,
              "double top_p truncation failed on V=248320 stagnation case: keep=%zu", keep);

        // In 500 draws the last kept token is expected about 1.4e-5 times. More than one hit means a biased tail.
        const int last_kept = ids.back();
        int last_hits = 0;
        for (int n = 0; n < 500; ++n) {
            if (s.sample(logits.data(), V) == last_kept) ++last_hits;
        }
        CHECK(last_hits <= 1, "tail token stagnation bias detected: last_hits=%d / 500", last_hits);
    }

    // top_p == 0.0f selects the top-1 token, with and without penalties.
    {
        float logits[4] = {1.0f, 3.0f, 2.5f, 0.5f};
        SamplerConfig cfg{};
        cfg.temperature = 0.8f;
        cfg.top_k = 0;
        cfg.top_p = 0.0f;
        cfg.seed = 123;
        Sampler s(cfg);
        CHECK(s.is_greedy(), "top_p=0.0f with no penalties should be greedy");
        for (int n = 0; n < 50; ++n) {
            CHECK(s.sample(logits, 4) == 1, "top_p=0.0f did not pick argmax=1");
        }
        // presence_penalty = 2.0 lowers the seen token 1 to 3.0 - 2.0 = 1.0, so token 2 (2.5) wins.
        cfg.presence_penalty = 2.0f;
        Sampler sp(cfg);
        sp.observe(1);
        for (int n = 0; n < 50; ++n) {
            CHECK(sp.sample(logits, 4) == 2, "top_p=0.0f with presence_penalty did not pick post-penalty argmax=2");
        }
    }

    // An unnormalized DraftDist is normalized, and a sampled token missing from cands still has its q subtracted.
    {
        float logits[3] = {0.0f, 0.0f, -100.0f}; // p(0)=0.5, p(1)=0.5
        SamplerConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 1.0f;
        cfg.seed = 42;
        Sampler s(cfg);

        // Raw draft weights {tok0: 2.0, tok1: 2.0} normalize to q = {0.5, 0.5}, equal to p, so every draft is
        // accepted. Unnormalized, q(0) = 2.0 against p(0) = 0.5 would reject 75% of them.
        DraftDist dd{};
        dd.count = 2;
        dd.sampled_id = 0;
        dd.sampled_q = 2.0f;
        dd.cands[0] = LogitCand{2.0f, 0u};
        dd.cands[1] = LogitCand{2.0f, 1u};
        for (int n = 0; n < 100; ++n) {
            bool acc = false;
            int tok = s.sample_or_accept_draft_dist(nullptr, 0, 0, logits, 3, 0, &dd, acc);
            CHECK(acc && tok == 0, "Normalized identical q=p should accept 100%% (got acc=%d tok=%d)", acc, tok);
        }

        // draft_tok 0 is absent from cands ({tok1: 0.2}) and carries sampled_q = 0.8, so q = {0: 0.8, 1: 0.2}
        // against p = {0: 0.5, 1: 0.5}. The residual must subtract q(0) = 0.8, which leaves token 0 no mass:
        // every rejection emits token 1.
        DraftDist dd_trunc{};
        dd_trunc.count = 1;
        dd_trunc.sampled_id = 0;
        dd_trunc.sampled_q = 0.8f;
        dd_trunc.cands[0] = LogitCand{0.2f, 1u};
        int rej_cnt = 0;
        for (int n = 0; n < 200; ++n) {
            bool acc = false;
            int tok = s.sample_or_accept_draft_dist(nullptr, 0, 0, logits, 3, 0, &dd_trunc, acc);
            if (!acc) {
                ++rej_cnt;
                CHECK(tok == 1, "Rejected truncated sampled_q failed to subtract q(0): emitted tok=%d", tok);
            }
        }
        CHECK(rej_cnt > 20, "Expected rejections when q(0)=0.8 > p(0)=0.5 (got %d/200)", rej_cnt);
    }

    // Compacted GPU candidates and full logits must apply the same support cutoff, max_v - 18.5 * T.
    {
        float full[4] = {20.0f, 19.0f, 0.0f, -5.0f}; // T = 1 gives cutoff 1.5, so only tokens 0 and 1 survive
        LogitCand cands[4] = {{20.0f, 0u}, {19.0f, 1u}, {0.0f, 2u}, {-5.0f, 3u}};
        SamplerConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 1.0f;
        cfg.presence_penalty = 0.5f;
        Sampler s(cfg);
        std::vector<int> ids_full, ids_cand;
        std::vector<double> p_full, p_cand;
        size_t kf = s.extract_target_distribution(nullptr, 0, 0, full, 4, ids_full, p_full);
        size_t kc = s.extract_target_distribution(cands, 4, 4, full, 4, ids_cand, p_cand);
        CHECK(kf == kc && ids_full == ids_cand,
              "Compacted vs full-logit support mismatch: kf=%zu vs kc=%zu", kf, kc);
        for (size_t i = 0; i < kf; ++i) {
            CHECK(std::fabs(p_full[i] - p_cand[i]) < 1e-6,
                  "Compacted vs full-logit prob mismatch at %zu: %.8f vs %.8f", i, p_full[i], p_cand[i]);
        }
    }

    // verify_linear_block with K=0 and draft_toks==nullptr must work cleanly in both greedy and sampled modes.
    {
        float row0[4] = {0.2f, 3.5f, 1.0f, -2.0f};
        const float* rows[1] = {row0};
        SamplerConfig gcfg{};
        gcfg.temperature = 0.0f;
        Sampler sg(gcfg);
        auto res_g = sg.verify_linear_block(0, nullptr, nullptr, rows, 4);
        CHECK(res_g.accepted_count == 0 && res_g.bonus_token == 1,
              "verify_linear_block greedy NULL draft_toks failed (acc=%d bonus=%d)",
              res_g.accepted_count, res_g.bonus_token);

        SamplerConfig scfg{};
        scfg.temperature = 1.0f;
        scfg.top_k = 0;
        scfg.top_p = 1.0f;
        scfg.seed = 99;
        Sampler ss(scfg);
        auto res_s = ss.verify_linear_block(0, nullptr, nullptr, rows, 4);
        CHECK(res_s.accepted_count == 0 && res_s.bonus_token >= 0 && res_s.bonus_token < 4,
              "verify_linear_block sampled NULL draft_toks failed (acc=%d bonus=%d)",
              res_s.accepted_count, res_s.bonus_token);
    }

    // verify_linear_block MergedQ::is_det regression:
    // (a) When draft_toks[0] is missing from a non-empty DraftDist (q(draft_tok) == 0), MergedQ must fall back
    //     to deterministic delta(draft_tok) so acceptance is p(draft_tok) (lossless), NOT 0%.
    // (b) When draft_toks[0] IS present in DraftDist with q == p, MergedQ must stay non-deterministic (100% accept).
    {
        // (a) Target p = {0: 0.5, 1: 0.25, 2: 0.25}; draft_tok = 0 absent from DraftDist {1: 0.5, 2: 0.5}.
        float row0[4] = {std::log(2.0f), 0.0f, 0.0f, -100.0f};
        float row1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* rows[2] = {row0, row1};
        int dtoks[1] = {0};
        DraftDist dd{};
        dd.count = 2;
        dd.sampled_id = 1;
        dd.sampled_q = 0.5f;
        dd.cands[0] = LogitCand{0.5f, 1u};
        dd.cands[1] = LogitCand{0.5f, 2u};

        SamplerConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k = 0;
        cfg.top_p = 1.0f;
        cfg.seed = 2026;
        Sampler s(cfg);
        constexpr int N = 10000;
        int acc_cnt = 0;
        int hist[4] = {0, 0, 0, 0};
        for (int n = 0; n < N; ++n) {
            auto r = s.verify_linear_block(1, dtoks, &dd, rows, 4);
            if (r.accepted_count == 1) {
                ++acc_cnt;
                ++hist[0];
            } else {
                CHECK(r.bonus_token == 1 || r.bonus_token == 2,
                      "MergedQ fallback emitted unexpected residual token %d", r.bonus_token);
                ++hist[r.bonus_token];
            }
        }
        const double emp0 = static_cast<double>(hist[0]) / N;
        const double emp1 = static_cast<double>(hist[1]) / N;
        const double emp2 = static_cast<double>(hist[2]) / N;
        CHECK(std::fabs(emp0 - 0.50) < 0.025 && std::fabs(emp1 - 0.25) < 0.025 && std::fabs(emp2 - 0.25) < 0.025,
              "MergedQ::is_det fallback not lossless: acc=%d/%d emp={%.4f, %.4f, %.4f}",
              acc_cnt, N, emp0, emp1, emp2);

        // (b) When draft_tok=0 IS in DraftDist with q == p = {0: 0.5, 1: 0.25, 2: 0.25}, every trial must accept.
        DraftDist dd_match{};
        dd_match.count = 3;
        dd_match.sampled_id = 0;
        dd_match.sampled_q = 0.5f;
        dd_match.cands[0] = LogitCand{0.50f, 0u};
        dd_match.cands[1] = LogitCand{0.25f, 1u};
        dd_match.cands[2] = LogitCand{0.25f, 2u};
        for (int n = 0; n < 200; ++n) {
            auto r = s.verify_linear_block(1, dtoks, &dd_match, rows, 4);
            CHECK(r.accepted_count == 1,
                  "MergedQ exact q==p should accept 100%%, got acc=%d bonus=%d",
                  r.accepted_count, r.bonus_token);
        }

        // observe_reversible with no penalties must be a safe no-op.
        CHECK(!s.has_penalties(), "Expected no penalties");
        CHECK(!s.observe_reversible(1), "observe_reversible without penalties should return false");
    }
    return true;
}

bool test_model_spec_regressions() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("mometal_test_modelspec_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    CHECK(!ec, "Failed to create temp root for model_spec tests");

    struct Cleanup {
        fs::path root;
        fs::path orig_cwd;
        bool had_hub_cache = false;
        std::string orig_hub_cache;
        ~Cleanup() {
            std::error_code cec;
            if (!orig_cwd.empty()) fs::current_path(orig_cwd, cec);
            if (had_hub_cache) ::setenv("HF_HUB_CACHE", orig_hub_cache.c_str(), 1);
            else ::unsetenv("HF_HUB_CACHE");
            fs::remove_all(root, cec);
        }
    } guard;
    guard.root = root;
    guard.orig_cwd = fs::current_path(ec);
    if (const char* prev = std::getenv("HF_HUB_CACHE"); prev != nullptr) {
        guard.had_hub_cache = true;
        guard.orig_hub_cache = prev;
    }

    const fs::path hub = root / "hub";
    const fs::path q4_snap = hub / "models--mlx-community--Qwen4-35B-A3B-4bit" / "snapshots" / "rev_q4";
    fs::create_directories(q4_snap, ec);
    { std::ofstream f(q4_snap / "config.json"); f << "{}"; }

    // Create an empty local dir named "qwen4" (no config.json) in a temp cwd: alias resolution must NOT be shadowed.
    const fs::path work = root / "work";
    fs::create_directories(work / "qwen4", ec);
    fs::current_path(work, ec);
    ::setenv("HF_HUB_CACHE", hub.c_str(), 1);
    {
        const std::string resolved = resolve_model_spec("qwen4", /*require_config=*/true);
        CHECK(resolved == q4_snap.string(),
              "Unusable local dir 'qwen4' shadowed HF alias: got %s, expected %s",
              resolved.c_str(), q4_snap.c_str());
    }

    // refs/main path traversal must be ignored in favor of a valid snapshot.
    const fs::path trav_repo = hub / "models--testorg--testrepo";
    const fs::path trav_evil = trav_repo / "evil";
    const fs::path trav_good = trav_repo / "snapshots" / "goodrev";
    fs::create_directories(trav_repo / "refs", ec);
    fs::create_directories(trav_evil, ec);
    fs::create_directories(trav_good, ec);
    { std::ofstream f(trav_evil / "config.json"); f << "{}"; }
    { std::ofstream f(trav_good / "config.json"); f << "{}"; }
    { std::ofstream f(trav_repo / "refs" / "main"); f << "../evil\n"; }
    {
        const std::string resolved = resolve_model_spec("testorg/testrepo", /*require_config=*/true);
        CHECK(resolved == trav_good.string(),
              "refs/main traversal was not rejected: got %s, expected %s",
              resolved.c_str(), trav_good.c_str());
    }

    // Path traversal inside org/repo must throw.
    {
        bool threw = false;
        try {
            (void)resolve_model_spec("testorg/repo..evil", /*require_config=*/true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "Invalid org/repo containing '..' did not throw");
    }

    // default_model_id: repo containing "--", trailing slash, and relative "." path.
    {
        const std::string id1 = default_model_id("/tmp/hub/models--mlx-community--Qwen4--35B--A3B/snapshots/abcdef/");
        CHECK(id1 == "Qwen4--35B--A3B", "default_model_id failed for repo with '--': got '%s'", id1.c_str());

        const std::string id2 = default_model_id(".");
        CHECK(id2 == "work", "default_model_id('.') should resolve cwd basename 'work', got '%s'", id2.c_str());
    }
    return true;
}

bool test_hc_dispatch() {
    using namespace q4m::hc_detail;
    // Simulate a fully capable device and then remove individual widths from each projection.
    bool available[HC_COUNT];
    std::fill_n(available, HC_COUNT, true);
    auto has = [&](int role, bool) { return available[role]; };
    CHECK(hc_small_rows(4, true, has) == 4, "keep native width");
    available[HC_DOWNV_C4] = hc_fits(HC_DOWNV_C4, false, 0, 384, 512);
    CHECK(hc_small_rows(4, true, has) == 3, "skip capped combine kernel");
    CHECK(hc_small_rows(4, false, has) == 4, "final kernel is independent");
    available[HC_UPV3] = hc_fits(HC_UPV3, true, 0, 224, 256);
    CHECK(hc_small_rows(4, true, has) == 2, "both projections must fit");
    CHECK(hc_fits(HC_DOWNV_C2, true, 0, 512, 512), "exact limit is legal");
    available[HC_DOWNV_C2] = hc_fits(HC_DOWNV_C2, false, 0, 448, 512);
    CHECK(hc_small_rows(4, true, has) == 1, "fall back to decode");
    CHECK(hc_small_rows(2, false, has) == 2, "respect remaining rows");
    for (int role : {HC_DOWNV_C1, HC_DOWNV_F1, HC_UPV1, HC_DOWN_C8}) {
        bool rejected = false;
        try {
            hc_fits(role, false, 1, 0, 256);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        CHECK(rejected, "required role %d must reject an insufficient limit", role);
    }
    return true;
}

} // namespace

int main() {
    std::printf("=== Host tests: core ===\n");
    auto run = [](const char* name, bool (*fn)()) {
        std::printf("[RUN ] %s\n", name);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        try {
            ok = fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  [EXC ] %s: %s\n", name, e.what());
            ok = false;
        }
        double ms = elapsed_ms(t0);
        if (ok) {
            ++g_passed;
            std::printf("[PASS] %s (%.2f ms)\n", name, ms);
        } else {
            ++g_failed;
            std::printf("[FAIL] %s (%.2f ms)\n", name, ms);
        }
    };

    run("1a. Sampler KH-K Monte Carlo losslessness (N=200k x 2)", test_sampler_khk_lossless);
    run("1b. q<=0 / NaN draft fallback losslessness (N=200k x 2)", test_q_le_zero_fallback_lossless);
    run("1c. DraftDistLookup duplicate-ID merge (linear+hash, N=150k x 2)", test_draft_dist_lookup_duplicate_merge);
    run("1e. philox4x32_10_u53 strict (0,1) bounds (N=1M)", test_philox_u53_bounds);
    run("1f. Sampler double top_p, top_p=0, normalized DraftDist & cutoff parity", test_sampler_hardening_regressions);
    run("2.  json.hpp O(N) escape parse, 20k dump & overflow rejection", test_json_regressions);
    run("3.  RadixKvPool lowest-slab, trim, COW retain/rollback & alloc rollback", test_radix_kv_pool_regressions);
    run("4.  SuffixCache arena isolation, non-periodic, Mode-2 & prefix dedup", test_suffix_cache_regressions);
    run("5.  BetaGeomHazardEstimator & SubmodularTreeDP regressions", test_hazard_and_dp_regressions);
    run("6.  CLI model_spec resolution, traversal rejection & default_model_id", test_model_spec_regressions);

    run("7.  Qwen4 HyperConn pipeline limits and block selection", test_hc_dispatch);

    std::printf("=== CPU Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
