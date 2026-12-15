// End-to-end tests on a synthetic Qwen3.8 model.
// Generates a small deterministic Qwen3.8 safetensors checkpoint with a bundled MTP drafter
// and runs the production engine on it (SafetensorsStore, MetalContext, Qwen38Model,
// RadixKvPool, PrefixCacheManager, Sampler, Tokenizer): KV16/KV8/KV4, RAM snapshots,
// MICACHE3 disk checkpoints, MTP speculative decoding, a Quest sparse KV budget and
// mid-prefill cancellation.

#include "metal_ctx.hpp"
#include "ane_builder.hpp"
#include "qwen38.hpp"
#include "qwen4.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        return false;                                                           \
    }                                                                           \
} while (0)

// ============================================================================
// Synthetic Qwen3.8 checkpoint builder (deterministic)
// ============================================================================

struct TinyCfg {
    static constexpr int H        = 256;
    static constexpr int INTER    = 512;
    static constexpr int LAYERS   = 4;    // 3 GDN layers (0, 1, 2) and 1 full-attention layer (3)
    static constexpr int FA_INT   = 4;
    static constexpr int HQ       = 6;    // GQA-6 (Quest needs it); head_dim = 256 enables bq48, m1_reg and p1_2d
    static constexpr int HKV      = 1;
    static constexpr int D        = 256;
    static constexpr int LIN_HK   = 2;
    static constexpr int LIN_HV   = 4;
    static constexpr int LIN_DK   = 128;
    static constexpr int LIN_DV   = 128;
    static constexpr int LIN_CONV = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV; // 1024
    static constexpr int VOCAB    = 2048; // BitScreen works in 2,048-row buckets and needs at least one
    static constexpr int IMG_TOK  = 2040;
};

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

class SyntheticSafetensorsWriter {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape,
                  const std::vector<uint16_t>& data) {
        append_tensor(name, "BF16", shape, data.data(), data.size() * sizeof(uint16_t));
    }

    void add_f32(const std::string& name, const std::vector<int64_t>& shape,
                 const std::vector<float>& data) {
        append_tensor(name, "F32", shape, data.data(), data.size() * sizeof(float));
    }

    void add_q4_linear(const std::string& prefix, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.015f) {
        const size_t n_words = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8);
        const size_t n_grps  = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 64);

        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) {
            w[i] = static_cast<uint32_t>(splitmix64(rng));
        }
        std::vector<uint16_t> s(n_grps);
        std::vector<uint16_t> b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            const float bi = -7.5f * sc; // centered around 0
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(bi);
        }

        append_tensor(prefix + ".weight", "U32",  {out_dim, in_dim / 8},  w.data(), w.size() * sizeof(uint32_t));
        append_tensor(prefix + ".scales", "BF16", {out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append_tensor(prefix + ".biases", "BF16", {out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }

    void add_q4_switch(const std::string& prefix, int experts, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.015f) {
        const size_t n_words = static_cast<size_t>(experts) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8);
        const size_t n_grps  = static_cast<size_t>(experts) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 64);
        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> s(n_grps), b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        append_tensor(prefix + ".weight", "U32",  {experts, out_dim, in_dim / 8},  w.data(), w.size() * sizeof(uint32_t));
        append_tensor(prefix + ".scales", "BF16", {experts, out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append_tensor(prefix + ".biases", "BF16", {experts, out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }

    void write_to(const std::string& path) const {
        Json::Object hdr;
        for (const auto& t : entries_) {
            Json::Object to;
            to["dtype"] = t.dtype;
            Json::Array sh;
            for (int64_t d : t.shape) sh.push_back(Json(d));
            to["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(t.off_begin)));
            offs.push_back(Json(static_cast<int64_t>(t.off_end)));
            to["data_offsets"] = Json(std::move(offs));
            hdr[t.name] = Json(std::move(to));
        }
        std::string hdr_json = Json(std::move(hdr)).dump();
        // Pad the header JSON with spaces so that the payload starts on a 64-byte boundary.
        while (((8u + hdr_json.size()) & 63u) != 0u) hdr_json.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr_json.size());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to create synthetic safetensors: " + path);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed writing synthetic safetensors: " + path);
    }

private:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t off_begin = 0;
        size_t off_end = 0;
    };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;

    void append_tensor(const std::string& name, const std::string& dtype,
                       const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        // Align every tensor to 16 bytes inside the payload.
        while ((blob_.size() & 15u) != 0u) blob_.push_back(0);
        const size_t begin = blob_.size();
        blob_.resize(begin + nbytes);
        if (nbytes > 0) std::memcpy(blob_.data() + begin, ptr, nbytes);
        entries_.push_back(Entry{name, dtype, shape, begin, begin + nbytes});
    }
};

static std::string utf8_encode_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

static void write_synthetic_tokenizer(const std::string& dir) {
    // The GPT-2 byte-to-unicode table, so that Tokenizer::load() maps all 256 byte values.
    std::vector<uint32_t> b2u(256, 0);
    std::vector<bool> direct(256, false);
    for (int b = 33; b <= 126; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 161; b <= 172; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 174; b <= 255; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    uint32_t extra = 256u;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) b2u[b] = extra++;
    }

    Json::Object vocab;
    for (int b = 0; b < 256; ++b) {
        vocab[utf8_encode_cp(b2u[b])] = Json(static_cast<int64_t>(b));
    }
    // A few merged BPE tokens.
    vocab["he"] = Json(static_cast<int64_t>(256));
    vocab["ll"] = Json(static_cast<int64_t>(257));
    vocab["hello"] = Json(static_cast<int64_t>(258));

    Json::Array merges;
    merges.push_back(Json(std::string("h e")));
    merges.push_back(Json(std::string("l l")));

    Json::Array added;
    auto push_added = [&](int id, const char* content, bool special) {
        Json::Object o;
        o["id"] = Json(static_cast<int64_t>(id));
        o["content"] = Json(std::string(content));
        o["special"] = Json(special);
        added.push_back(Json(std::move(o)));
    };
    push_added(2032, "<|endoftext|>", true);
    push_added(2033, "<|im_start|>", true);
    push_added(2034, "<|im_end|>", true);
    push_added(2035, "<think>", false);
    push_added(2036, "</think>", false);
    push_added(2037, "<tool_call>", false);
    push_added(2038, "</tool_call>", false);
    push_added(TinyCfg::IMG_TOK, "<|image_pad|>", true);

    Json::Object norm;
    norm["type"] = "NFC";

    Json::Object model;
    model["type"] = "BPE";
    model["vocab"] = Json(std::move(vocab));
    model["merges"] = Json(std::move(merges));

    Json::Object root;
    root["normalizer"] = Json(std::move(norm));
    root["added_tokens"] = Json(std::move(added));
    root["model"] = Json(std::move(model));

    {
        std::ofstream ofs(dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(root)).dump();
    }
    {
        Json::Object tc;
        tc["eos_token"] = "<|im_end|>";
        std::ofstream ofs(dir + "/tokenizer_config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(tc)).dump();
    }
}

static void build_synthetic_qwen38_dir(const std::string& dir) {
    // 1. config.json
    Json::Object rp;
    rp["partial_rotary_factor"] = 0.25;
    rp["rope_theta"] = 10000000.0;

    Json::Object cfg;
    cfg["model_type"] = "qwen3_5";
    cfg["hidden_size"] = TinyCfg::H;
    cfg["intermediate_size"] = TinyCfg::INTER;
    cfg["num_hidden_layers"] = TinyCfg::LAYERS;
    cfg["full_attention_interval"] = TinyCfg::FA_INT;
    cfg["num_attention_heads"] = TinyCfg::HQ;
    cfg["num_key_value_heads"] = TinyCfg::HKV;
    cfg["head_dim"] = TinyCfg::D;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["linear_num_key_heads"] = TinyCfg::LIN_HK;
    cfg["linear_num_value_heads"] = TinyCfg::LIN_HV;
    cfg["linear_key_head_dim"] = TinyCfg::LIN_DK;
    cfg["linear_value_head_dim"] = TinyCfg::LIN_DV;
    cfg["vocab_size"] = TinyCfg::VOCAB;
    cfg["tie_word_embeddings"] = false;
    cfg["image_token_id"] = TinyCfg::IMG_TOK;
    cfg["rope_parameters"] = Json(std::move(rp));
    {
        std::ofstream ofs(dir + "/config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(cfg)).dump();
    }

    // 2. model.safetensors
    uint64_t rng = 0x123456789ABCDEF0ull;
    SyntheticSafetensorsWriter sw;

    auto make_norm = [&](int n, float base_val = 0.05f) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f;
            v[static_cast<size_t>(i)] = f32_to_bf16(base_val + 0.05f * (u - 0.5f));
        }
        return v;
    };

    sw.add_q4_linear("model.embed_tokens", TinyCfg::VOCAB, TinyCfg::H, rng, 0.04f);
    sw.add_q4_linear("lm_head", TinyCfg::VOCAB, TinyCfg::H, rng, 0.02f);
    sw.add_bf16("model.norm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));

    for (int i = 0; i < TinyCfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % TinyCfg::FA_INT) != 0;
        sw.add_bf16(lp + "input_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_bf16(lp + "post_attention_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));

        if (is_linear) {
            sw.add_q4_linear(lp + "linear_attn.in_proj_qkv", TinyCfg::LIN_CONV, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_z",   TinyCfg::LIN_HV * TinyCfg::LIN_DV, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_b",   TinyCfg::LIN_HV, TinyCfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_a",   TinyCfg::LIN_HV, TinyCfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.out_proj",    TinyCfg::H, TinyCfg::LIN_HV * TinyCfg::LIN_DV, rng, 0.015f);
            sw.add_bf16(lp + "linear_attn.conv1d.weight", {TinyCfg::LIN_CONV, 4}, make_norm(TinyCfg::LIN_CONV * 4, 0.1f));
            sw.add_bf16(lp + "linear_attn.A_log",         {TinyCfg::LIN_HV}, make_norm(TinyCfg::LIN_HV, -1.5f));
            sw.add_bf16(lp + "linear_attn.dt_bias",       {TinyCfg::LIN_HV}, make_norm(TinyCfg::LIN_HV, -1.0f));
            sw.add_bf16(lp + "linear_attn.norm.weight",   {TinyCfg::LIN_DV}, make_norm(TinyCfg::LIN_DV, 0.9f));
        } else {
            sw.add_q4_linear(lp + "self_attn.q_proj", 2 * TinyCfg::HQ * TinyCfg::D, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.k_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.v_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.o_proj", TinyCfg::H, TinyCfg::HQ * TinyCfg::D,     rng, 0.015f);
            sw.add_bf16(lp + "self_attn.q_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
            sw.add_bf16(lp + "self_attn.k_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        }

        sw.add_q4_linear(lp + "mlp.gate_proj", TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.up_proj",   TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.down_proj", TinyCfg::H, TinyCfg::INTER, rng, 0.015f);
    }

    // 3. Bundled 1-layer MTP drafter (mtp.*)
    sw.add_q4_linear("mtp.fc", TinyCfg::H, 2 * TinyCfg::H, rng, 0.015f);
    sw.add_bf16("mtp.pre_fc_norm_embedding.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    sw.add_bf16("mtp.pre_fc_norm_hidden.weight",    {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    sw.add_bf16("mtp.norm.weight",                  {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    {
        const std::string lp = "mtp.layers.0.";
        sw.add_bf16(lp + "input_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_bf16(lp + "post_attention_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_q4_linear(lp + "self_attn.q_proj", 2 * TinyCfg::HQ * TinyCfg::D, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.k_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.v_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.o_proj", TinyCfg::H, TinyCfg::HQ * TinyCfg::D,     rng, 0.015f);
        sw.add_bf16(lp + "self_attn.q_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        sw.add_bf16(lp + "self_attn.k_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        sw.add_q4_linear(lp + "mlp.gate_proj", TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.up_proj",   TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.down_proj", TinyCfg::H, TinyCfg::INTER, rng, 0.015f);
    }

    sw.write_to(dir + "/model.safetensors");
    write_synthetic_tokenizer(dir);
}

static bool check_logits_finite_and_argmax(const float* logits, int V, int gpu_argmax, const char* label) {
    CHECK(logits != nullptr, "%s: null logits", label);
    float max_v = -INFINITY;
    int cpu_argmax = -1;
    for (int i = 0; i < V; ++i) {
        CHECK(std::isfinite(logits[i]), "%s: non-finite logit at %d (%f)", label, i, logits[i]);
        if (logits[i] > max_v) { max_v = logits[i]; cpu_argmax = i; }
    }
    CHECK(gpu_argmax == cpu_argmax, "%s: gpu_argmax=%d != cpu_argmax=%d (max=%.6f)",
          label, gpu_argmax, cpu_argmax, max_v);
    return true;
}

static float max_abs_diff(const std::vector<float>& a, const float* b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

struct TempDirGuard {
    std::string path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

// ============================================================================
// Tests
// ============================================================================

static bool test_kv_prefill_vs_decode_parity(MetalContext& ctx, const std::string& model_dir) {
    std::vector<int> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 10 + (i * 37) % 1900;

    for (int kv_bits : {16, 8, 4}) {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/kv_bits, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                      /*dflash_dir=*/"off", /*ane_rows=*/256);

        // Prefill [0..39] in one call.
        int am_bulk = -1;
        const float* lg_bulk = m.forward(prompt.data(), 40, &am_bulk);
        if (!check_logits_finite_and_argmax(lg_bulk, TinyCfg::VOCAB, am_bulk, "bulk_prefill")) return false;
        std::vector<float> ref(lg_bulk, lg_bulk + TinyCfg::VOCAB);

        // Reset, prefill [0..31], then decode [32..39] one token at a time, starting on a new 32-token KV page.
        m.reset();
        CHECK(m.position() == 0, "kv%d: reset did not zero position", kv_bits);
        int am_inc = -1;
        const float* lg_inc = m.forward(prompt.data(), 32, &am_inc);
        if (!check_logits_finite_and_argmax(lg_inc, TinyCfg::VOCAB, am_inc, "prefix32")) return false;
        for (int t = 32; t < 40; ++t) {
            lg_inc = m.forward(&prompt[static_cast<size_t>(t)], 1, &am_inc);
        }
        if (!check_logits_finite_and_argmax(lg_inc, TinyCfg::VOCAB, am_inc, "inc_decode")) return false;
        const float diff = max_abs_diff(ref, lg_inc);
        std::printf("    KV%-2d: prefill vs M=1 incremental max_diff=%.5f, argmax=%d (ref=%d)\n",
                    kv_bits, diff, am_inc, am_bulk);
        CHECK(diff < 0.05f, "kv%d: prefill vs incremental decode diverged (max_diff=%.5f)", kv_bits, diff);
        CHECK(am_inc == am_bulk, "kv%d: argmax mismatch bulk=%d vs inc=%d", kv_bits, am_bulk, am_inc);
    }
    return true;
}

static bool test_ram_snapshot_and_disk_micache3(MetalContext& ctx, const std::string& model_dir,
                                                const std::string& cache_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/256);

    std::vector<int> shared(40);
    for (int i = 0; i < 40; ++i) shared[static_cast<size_t>(i)] = 20 + (i * 53) % 1900;
    std::vector<int> branch_a = shared;
    std::vector<int> branch_b = shared;
    for (int i = 0; i < 12; ++i) {
        branch_a.push_back(100 + i * 7);
        branch_b.push_back(500 + i * 11);
    }

    // 1. Cold reference on branch_b.
    int am_ref = -1;
    const float* lg_ref = m.forward(branch_b.data(), static_cast<int>(branch_b.size()), &am_ref);
    if (!check_logits_finite_and_argmax(lg_ref, TinyCfg::VOCAB, am_ref, "cold_branch_b")) return false;
    std::vector<float> ref_b(lg_ref, lg_ref + TinyCfg::VOCAB);

    // 2. Prefill shared, save a RAM snapshot and a MICACHE3 file, advance on branch_a, restore RAM, run branch_b.
    m.reset();
    PrefixCacheManager pcm(cache_dir, /*max_bytes=*/64ull << 20);
    int am_sh = -1;
    (void)m.forward(shared.data(), static_cast<int>(shared.size()), &am_sh);
    CHECK(m.save_ram_snapshot(shared, {}, /*pin_priority=*/2), "save_ram_snapshot failed");
    CHECK(pcm.save(m, shared, {}, /*min_advance_tokens=*/16, /*skip_if_busy=*/false), "disk save failed");
    m.wait_pending_save();

    // Advance onto branch_a. This changes the GDN state and writes to copy-on-write KV pages.
    (void)m.forward(branch_a.data() + 40, 12, &am_sh);
    CHECK(m.position() == 52, "branch_a position mismatch: %d", m.position());

    // Restore the RAM snapshot for branch_b.
    std::vector<int> restored_toks;
    std::vector<uint64_t> restored_imgs;
    int got_ram = m.restore_best_ram_snapshot(branch_b, restored_toks, {}, &restored_imgs);
    CHECK(got_ram == 40, "RAM snapshot expected 40, got %d", got_ram);
    int am_ram = -1;
    const float* lg_ram = m.forward(branch_b.data() + 40, 12, &am_ram);
    if (!check_logits_finite_and_argmax(lg_ram, TinyCfg::VOCAB, am_ram, "ram_restore_b")) return false;
    const float diff_ram = max_abs_diff(ref_b, lg_ram);
    CHECK(diff_ram < 0.05f, "RAM snapshot restore diverged: max_diff=%.5f", diff_ram);
    CHECK(am_ram == am_ref, "RAM snapshot argmax mismatch: %d vs %d", am_ram, am_ref);

    // 3. Reset, clear the RAM snapshots, restore from the MICACHE3 file and run branch_b.
    m.reset();
    m.clear_ram_snapshots();
    restored_toks.clear();
    restored_imgs.clear();
    int got_disk = pcm.try_restore(m, branch_b, restored_toks, {}, &restored_imgs);
    CHECK(got_disk == 40, "Disk MICACHE3 restore expected 40, got %d", got_disk);
    int am_disk = -1;
    const float* lg_disk = m.forward(branch_b.data() + 40, 12, &am_disk);
    if (!check_logits_finite_and_argmax(lg_disk, TinyCfg::VOCAB, am_disk, "disk_restore_b")) return false;
    const float diff_disk = max_abs_diff(ref_b, lg_disk);
    CHECK(diff_disk < 0.05f, "Disk MICACHE3 restore diverged: max_diff=%.5f", diff_disk);
    CHECK(am_disk == am_ref, "Disk MICACHE3 argmax mismatch: %d vs %d", am_disk, am_ref);

    // 4. Verify explicit interior breakpoint disk saves bypass the tokens/8 scaling throttle.
    //    At pos=44 (+4 beyond 40): scaled advance requires max(4, 44/8=5)=5 (skipped), while
    //    unscaled explicit advance requires 4 (persisted).
    m.reset();
    (void)m.forward(branch_b.data(), 44, &am_disk);
    std::vector<int> prefix44(branch_b.begin(), branch_b.begin() + 44);
    CHECK(!pcm.save(m, prefix44, {}, /*min_advance_tokens=*/4, /*skip_if_busy=*/false,
                    /*scale_advance_with_len=*/true),
          "Expected scaled advance (44/8=5 > 4) to suppress save");
    CHECK(pcm.save(m, prefix44, {}, /*min_advance_tokens=*/4, /*skip_if_busy=*/false,
                   /*scale_advance_with_len=*/false),
          "Expected unscaled explicit cache_control save to persist at +4 advance");
    m.wait_pending_save();

    std::printf("    RAM restore diff=%.5f, Disk MICACHE3 restore diff=%.5f (argmax=%d)\n",
                diff_ram, diff_disk, am_ref);
    return true;
}

static bool test_mtp_speculative_and_bitscreen(MetalContext& ctx, const std::string& model_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"auto", /*mtp_depth=*/5,
                  /*enable_pld=*/true, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/256);
    CHECK(m.has_mtp(), "Expected bundled MTP drafter to be active");
    CHECK(m.supports_mtp_sampled(), "Expected sampled MTP to be supported");

    std::vector<int> prompt(48);
    for (int i = 0; i < 48; ++i) prompt[static_cast<size_t>(i)] = 15 + (i * 29) % 1900;
    int tok = -1;
    const float* lg = m.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
    if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, tok, "mtp_prefill")) return false;

    // Greedy speculative rounds
    int cur = tok;
    int total_g = 0;
    for (int r = 0; r < 6; ++r) {
        int prev_pos = m.position();
        std::vector<int> out;
        m.forward_mtp_greedy(cur, out);
        CHECK(!out.empty(), "MTP greedy returned empty batch");
        for (int t : out) CHECK(t >= 0 && t < TinyCfg::VOCAB, "MTP greedy OOB token %d", t);
        CHECK(m.position() == prev_pos + static_cast<int>(out.size()),
              "MTP greedy pos mismatch: %d vs %d+%zu", m.position(), prev_pos, out.size());
        cur = out.back();
        total_g += static_cast<int>(out.size());
    }

    // Sampled speculative rounds (T=0.7)
    m.reset();
    lg = m.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
    if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, tok, "mtp_sampled_prefill")) return false;
    SamplerConfig sc{};
    sc.temperature = 0.7f;
    sc.top_k = 20;
    sc.top_p = 0.95f;
    sc.seed = 42;
    Sampler sampler(sc);
    for (int id : prompt) sampler.observe(id);
    cur = sampler.sample(lg, TinyCfg::VOCAB);
    int total_s = 0;
    for (int r = 0; r < 6; ++r) {
        sampler.observe(cur);
        int prev_pos = m.position();
        std::vector<int> out;
        m.forward_mtp_sampled(cur, sampler, out);
        CHECK(!out.empty(), "MTP sampled returned empty batch");
        for (int t : out) CHECK(t >= 0 && t < TinyCfg::VOCAB, "MTP sampled OOB token %d", t);
        CHECK(m.position() == prev_pos + static_cast<int>(out.size()),
              "MTP sampled pos mismatch: %d vs %d+%zu", m.position(), prev_pos, out.size());
        cur = out.back();
        total_s += static_cast<int>(out.size());
    }
    std::printf("    MTP speculative OK: greedy=%d tok (6 rnd), sampled=%d tok (6 rnd)\n", total_g, total_s);
    return true;
}

static bool test_quest_sparse_and_prefill_cancel(MetalContext& ctx, const std::string& model_dir) {
    // 1. sparse_kv_budget = 1152 with a 3300-token prefill (104 pages of 32 tokens).
    {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/4096, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/1152,
                      /*dflash_dir=*/"off", /*ane_rows=*/256);
        std::vector<int> long_p(3300);
        for (int i = 0; i < 3300; ++i) long_p[static_cast<size_t>(i)] = 5 + (i * 131) % 1900;
        int am = -1;
        const float* lg = m.forward(long_p.data(), static_cast<int>(long_p.size()), &am);
        if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "quest_prefill_3300")) return false;
        // Decode 4 tokens with the sparse KV budget set.
        for (int s = 0; s < 4; ++s) {
            lg = m.forward(&am, 1, &am);
            if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "quest_decode")) return false;
        }
        std::printf("    Quest sparse KV (3300+4 tok, budget=1152): OK (pos=%d)\n", m.position());
    }

    // 2. Cancel in the middle of a prefill, then resume.
    {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/2048, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                      /*dflash_dir=*/"off", /*ane_rows=*/256);
        std::vector<int> p(1100);
        for (int i = 0; i < 1100; ++i) p[static_cast<size_t>(i)] = 3 + (i * 41) % 1900;
        int checks = 0;
        m.set_prefill_cancel_check([&]() -> bool { return (++checks >= 2); });
        int am = -1;
        (void)m.forward(p.data(), static_cast<int>(p.size()), &am);
        CHECK(m.was_prefill_cancelled(), "Expected prefill to report cancelled");
        const int salvaged = m.position();
        CHECK(salvaged > 0 && salvaged < 1100, "Expected partial salvage in (0, 1100), got %d", salvaged);

        // Clear the cancel check and prefill the rest.
        m.set_prefill_cancel_check({});
        const float* lg = m.forward(p.data() + salvaged, 1100 - salvaged, &am);
        CHECK(!m.was_prefill_cancelled(), "Follow-up prefill should not be cancelled");
        CHECK(m.position() == 1100, "Expected pos=1100 after follow-up, got %d", m.position());
        if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "post_cancel_resume")) return false;
        std::printf("    Mid-prefill cancel + resume: salvaged=%d -> finished=%d OK\n", salvaged, m.position());
    }
    return true;
}

static bool test_tokenizer_e2e(const std::string& model_dir) {
    Tokenizer tok;
    tok.load(model_dir, "qwen38");

    const std::string s = "hello world! 123";
    auto ids = tok.encode(s, /*parse_special=*/false);
    CHECK(!ids.empty(), "Tokenizer produced empty ids");
    const std::string dec = tok.decode(ids, /*skip_special=*/true);
    CHECK(dec == s, "Tokenizer round-trip mismatch: '%s' vs '%s'", dec.c_str(), s.c_str());

    // NFC: 'e' followed by U+0301 (combining acute) must encode like the precomposed U+00E9.
    const std::string nfd = "cafe\xCC\x81";
    const std::string nfc = "caf\xC3\xA9";
    CHECK(tok.encode(nfd, false) == tok.encode(nfc, false), "NFC normalization mismatch");

    // Chat template encoding with cache breakpoint tracking.
    std::vector<ChatMessage> msgs;
    ChatMessage sys; sys.role = "system"; sys.content = "You are concise."; sys.cache_breakpoint = true;
    ChatMessage usr; usr.role = "user"; usr.content = "hello";
    msgs.push_back(sys);
    msgs.push_back(usr);
    std::vector<size_t> bps;
    auto cids = tok.encode_chat_template(msgs, /*add_generation_prompt=*/true, "none", {}, nullptr, true, &bps);
    CHECK(!cids.empty(), "Chat template produced empty tokens");
    CHECK(!bps.empty() && bps[0] > 0 && bps[0] < cids.size(), "Expected valid cache breakpoint");

    // split_assistant_thinking must keep prose that mentions "</think>" without a preceding "<think>".
    {
        std::vector<ChatMessage> tmsgs;
        ChatMessage u1; u1.role = "user"; u1.content = "explain tags";
        ChatMessage a1; a1.role = "assistant"; a1.content = "Use </think> to close a block.";
        ChatMessage u2; u2.role = "user"; u2.content = "thanks";
        tmsgs.push_back(u1); tmsgs.push_back(a1); tmsgs.push_back(u2);
        std::string rendered = tok.decode(tok.encode_chat_template(tmsgs, /*add_generation_prompt=*/false, "none"),
                                          /*skip_special=*/false);
        CHECK(rendered.find("Use </think> to close a block.") != std::string::npos,
              "split_assistant_thinking deleted ordinary text before bare </think>:\n%s", rendered.c_str());
    }
    // Non-string tool-call arguments must render with ", " and ": " separators, as the Jinja tojson filter does.
    {
        std::vector<ChatMessage> tmsgs;
        ChatMessage u1; u1.role = "user"; u1.content = "call tool";
        ChatMessage a1; a1.role = "assistant";
        a1.tool_calls.push_back(ToolCall{"call_1", "calc", R"({"cfg":{"a":1,"b":[2,3]}})"});
        tmsgs.push_back(u1); tmsgs.push_back(a1);
        auto tids = tok.encode_chat_template(tmsgs, /*add_generation_prompt=*/false, "none");
        std::string dec_t = tok.decode(tids, /*skip_special=*/false);
        CHECK(dec_t.find(R"({"a": 1, "b": [2, 3]})") != std::string::npos,
              "encode_chat_template Qwen tool JSON did not use spaced separators:\n%s", dec_t.c_str());
    }
    // NFC with 4,000 combining marks in reverse CCC order must finish in under 200 ms.
    {
        std::string stress = "a";
        stress.reserve(1 + 4000 * 2);
        // 2,000 U+0301 (CCC 230) then 2,000 U+0323 (CCC 220): quadratic for an insertion sort.
        for (int k = 0; k < 2000; ++k) stress += "\xCC\x81";
        for (int k = 0; k < 2000; ++k) stress += "\xCC\xA3";
        auto t0 = std::chrono::steady_clock::now();
        auto sids = tok.encode(stress, false);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!sids.empty() && ms < 200.0, "NFC combining stress too slow or empty (ms=%.1f)", ms);
    }
    std::printf("    Tokenizer E2E: round-trip + NFC (O(N log N)) + chat/thinking/spaced-tool-JSON (%zu tok, bp=%zu) OK\n",
                cids.size(), bps[0]);
    return true;
}

static bool test_cache_integrity_and_reset_determinism(MetalContext& ctx, const std::string& model_dir,
                                                       const std::string& tmp_root) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/256);

    // 1. Two runs separated by reset() must give identical logits, so reset() must clear all state (gdn_sr_step_ too).
    std::vector<int> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 17 + (i * 43) % 1900;
    int am1 = -1;
    (void)m.forward(prompt.data(), 36, &am1);
    const float* lg1 = nullptr;
    for (int t = 36; t < 40; ++t) lg1 = m.forward(&prompt[static_cast<size_t>(t)], 1, &am1);
    std::vector<float> run1(lg1, lg1 + TinyCfg::VOCAB);

    m.reset();
    int am2 = -1;
    (void)m.forward(prompt.data(), 36, &am2);
    const float* lg2 = nullptr;
    for (int t = 36; t < 40; ++t) lg2 = m.forward(&prompt[static_cast<size_t>(t)], 1, &am2);
    const float det_diff = max_abs_diff(run1, lg2);
    CHECK(det_diff == 0.0f && am1 == am2,
          "reset() determinism broken: max_diff=%.8f, argmax %d vs %d", det_diff, am1, am2);

    // 2. Save a valid MICACHE3 checkpoint, then check that each damaged copy is rejected.
    const std::string cdir = tmp_root + "/tamper";
    fs::create_directories(cdir);
    const std::string valid_path = cdir + "/valid.micache";
    CHECK(m.save_state_to_file(valid_path, prompt, {}), "save_state_to_file failed");
    m.wait_pending_save();

    std::vector<uint8_t> raw;
    {
        std::ifstream ifs(valid_path, std::ios::binary | std::ios::ate);
        CHECK(ifs.good(), "Failed to read valid.micache");
        const auto sz = static_cast<size_t>(ifs.tellg());
        raw.resize(sz);
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(sz));
        CHECK(ifs.good(), "Failed to slurp valid.micache");
    }

    auto write_buf = [](const std::string& p, const std::vector<uint8_t>& buf) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    const int pos_before = m.position();
    std::vector<int> dummy_toks;
    std::vector<uint64_t> dummy_imgs;

    // (a) One bit flipped in PrefixCacheHeader::reserved
    {
        auto bad = raw;
        bad[offsetof(PrefixCacheHeader, reserved)] ^= 0x01u;
        const std::string p = cdir + "/bad_hdr.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Header reserved 1-bit flip was not rejected");
    }
    // (b) MICACHE_V3_FLAG_HAS_CHECKSUM cleared in MicacheV3Ext
    {
        auto bad = raw;
        const size_t v3_off = sizeof(PrefixCacheHeader) + prompt.size() * sizeof(int) + sizeof(MultimodalCacheMeta);
        MicacheV3Ext ext{};
        std::memcpy(&ext, bad.data() + v3_off, sizeof(ext));
        ext.flags &= ~MICACHE_V3_FLAG_HAS_CHECKSUM;
        std::memcpy(bad.data() + v3_off, &ext, sizeof(ext));
        const std::string p = cdir + "/bad_nochecksum.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "MICACHE3 without HAS_CHECKSUM flag was not rejected");
    }
    // (c) One bit flipped in the last byte of the model state
    {
        auto bad = raw;
        bad.back() ^= 0x80u;
        const std::string p = cdir + "/bad_payload.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Payload 1-bit flip was not rejected");
    }
    // (d) One extra byte after the end
    {
        auto bad = raw;
        bad.push_back(0x42u);
        const std::string p = cdir + "/bad_trailing.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Trailing garbage byte was not rejected");
    }
    // (e) A symlink to the valid file (the loader opens with O_NOFOLLOW)
    {
        const std::string sym = cdir + "/symlink.micache";
        fs::create_symlink(valid_path, sym);
        CHECK(!m.load_state_from_file(sym, dummy_toks, dummy_imgs),
              "Symlink .micache was not rejected");
    }
    CHECK(m.position() == pos_before, "Failed loads mutated live model position (%d -> %d)", pos_before, m.position());

    // 3. Editing one byte of a weight shard, with the size unchanged, must change compute_model_hash.
    {
        const std::string wdir = tmp_root + "/weight_fp_test";
        fs::create_directories(wdir);
        const std::string st_copy = wdir + "/model.safetensors";
        fs::copy_file(model_dir + "/model.safetensors", st_copy);
        ModelInfo mi_copy = m.info();
        mi_copy.model_dir = wdir;
        const uint64_t h_before = compute_model_hash(mi_copy);
        // Change one byte in the middle of the shard. The file size stays the same.
        const uint64_t fsz = fs::file_size(st_copy);
        {
            std::fstream fs_rw(st_copy, std::ios::in | std::ios::out | std::ios::binary);
            fs_rw.seekg(static_cast<std::streamoff>(fsz / 2));
            char b = 0;
            fs_rw.read(&b, 1);
            b ^= 0x5A;
            fs_rw.seekp(static_cast<std::streamoff>(fsz / 2));
            fs_rw.write(&b, 1);
        }
        CHECK(fs::file_size(st_copy) == fsz, "File size unexpectedly changed");
        const uint64_t h_after = compute_model_hash(mi_copy);
        CHECK(h_before != h_after, "Same-size weight byte edit failed to invalidate compute_model_hash");
    }

    std::printf("    Determinism diff=%.6f, 5/5 MICACHE3 tamper rejections, weight-content hash invalidation OK\n",
                det_diff);
    return true;
}

static bool test_ane_builder_and_pack_verification(const std::string& model_dir, const std::string& tmp_root) {
    // Work on a copy of the synthetic model, because the test changes the mtime of its weights.
    const std::string mcopy = tmp_root + "/ane_model_copy";
    const std::string pack  = tmp_root + "/ane_pack_hf4";
    fs::create_directories(mcopy);
    fs::copy_file(model_dir + "/config.json", mcopy + "/config.json");
    fs::copy_file(model_dir + "/model.safetensors", mcopy + "/model.safetensors");

    // 1. A partial build (layers 0-1) must not write .ane_build_meta_hf4 and must fail verification.
    AneBuildOptions bopt;
    bopt.model_dir = mcopy;
    bopt.out_dir = pack;
    bopt.format = "hf4";
    bopt.tag = "hf4";
    bopt.layers_spec = "0-1";
    bopt.rows = 256;
    bopt.conv4d = true;
    bopt.workers = 2;
    AneBuildResult r_part = build_ane_mlps_native(bopt);
    CHECK(r_part.ok && r_part.built_layers == 2, "Partial ANE build failed: %s", r_part.error.c_str());
    CHECK(!fs::exists(pack + "/.ane_build_meta_hf4"),
          "Partial --layers build erroneously certified .ane_build_meta_hf4");
    std::string reason;
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
          "Partial pack unexpectedly passed verify_ane_pack_matches_model (require_meta=true)");
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/false, 256, 1, &reason),
          "Partial pack unexpectedly passed verify_ane_pack_matches_model (require_meta=false)");

    // 2. A full build must write .ane_build_meta_hf4 and pass verification with matching rows and conv4d.
    bopt.layers_spec = "all";
    AneBuildResult r_full = build_ane_mlps_native(bopt);
    CHECK(r_full.ok && r_full.built_layers == TinyCfg::LAYERS, "Full ANE build failed: %s", r_full.error.c_str());
    CHECK(fs::exists(pack + "/.ane_build_meta_hf4"), "Full build did not emit .ane_build_meta_hf4");
    CHECK(verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
          "Valid full pack failed verification: %s", reason.c_str());
    // A wrong expected rows or conv4d value must be rejected.
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 64, 1, &reason),
          "Wrong expected_rows=64 was not rejected");
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 0, &reason),
          "Wrong expected_conv4d=0 was not rejected");

    // 3. A changed mtime on model.safetensors must invalidate the pack fingerprint.
    {
        auto old_t = fs::last_write_time(mcopy + "/model.safetensors");
        fs::last_write_time(mcopy + "/model.safetensors", old_t + std::chrono::seconds(5));
        CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/false, 0, -1, &reason),
              "Stale ANE pack after model modification was not rejected");
        // Restore the mtime, then check that a deleted layer 3 bundle is caught.
        fs::last_write_time(mcopy + "/model.safetensors", old_t);
        CHECK(verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
              "Restored mtime should pass again: %s", reason.c_str());
        fs::remove_all(pack + "/L3_mlp_p0_hf4.mlmodelc");
        CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
              "Pack missing L3 was not rejected");
    }

    std::printf("    ANE builder (partial-cert guard, full build %.0fms, fingerprint & missing-layer rejection) OK\n",
                r_full.elapsed_sec * 1000.0);
    return true;
}

static bool test_http_server_protocol_and_sse(MetalContext& ctx, const std::string& model_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/1024, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/256);
    Tokenizer tok;
    tok.load(model_dir, "qwen38");

    ServerConfig scfg{};
    scfg.model_id = "tiny-qwen38";
    scfg.enable_keep_warm = false;

    auto send_http_cfg = [&](const ServerConfig& cfg_in, const std::string& raw_req) -> std::string {
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            throw std::runtime_error("socketpair failed");
        }
        std::thread srv_thr([&]() {
            serve_single_http_connection(m, tok, cfg_in, fds[0]);
        });
        size_t sent = 0;
        while (sent < raw_req.size()) {
            ssize_t w = ::send(fds[1], raw_req.data() + sent, raw_req.size() - sent, 0);
            if (w <= 0) break;
            sent += static_cast<size_t>(w);
        }
        std::string resp;
        char buf[4096];
        while (true) {
            ssize_t r = ::recv(fds[1], buf, sizeof(buf), 0);
            if (r <= 0) break;
            resp.append(buf, static_cast<size_t>(r));
        }
        ::close(fds[1]);
        srv_thr.join();
        return resp;
    };
    auto send_http = [&](const std::string& raw_req) -> std::string {
        return send_http_cfg(scfg, raw_req);
    };

    // 1. GET /health -> 200 OK
    {
        std::string r = send_http("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("HTTP/1.1 200 OK") == 0 && r.find("\"status\":\"ok\"") != std::string::npos,
              "GET /health failed: %s", r.c_str());
    }

    // 2. HTTP/1.0 with Transfer-Encoding: chunked must be rejected with 400 Bad Request.
    {
        std::string r = send_http(
            "POST /v1/messages HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n");
        CHECK(r.find("HTTP/1.1 400 Bad Request") == 0,
              "HTTP/1.0 Transfer-Encoding was not rejected: %s", r.c_str());
    }

    // 3. A bare CR in a chunk extension and a malformed trailer must each be rejected with 400.
    {
        std::string r1 = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "2;ext=\rbad\r\n{}\r\n0\r\n\r\n");
        CHECK(r1.find("HTTP/1.1 400 Bad Request") == 0,
              "Chunked extension with bare CR was not rejected: %s", r1.c_str());
        std::string r2 = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "2\r\n{}\r\n0\r\nBadTrailerNoColon\r\n\r\n");
        CHECK(r2.find("HTTP/1.1 400 Bad Request") == 0,
              "Malformed chunked trailer was not rejected: %s", r2.c_str());
    }

    // 4. An unknown message role and an invalid JSON escape must each be rejected with 400.
    {
        std::string b_role = R"({"model":"tiny-qwen38","max_tokens":4,"messages":[{"role":"hacker","content":"hi"}]})";
        std::string r_role = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_role.size()) + "\r\n\r\n" + b_role);
        CHECK(r_role.find("HTTP/1.1 400 Bad Request") == 0,
              "Unknown role was not rejected: %s", r_role.c_str());

        std::string b_esc = "{\"model\":\"tiny-qwen38\",\"messages\":[{\"role\":\"user\",\"content\":\"\\x41\"}]}";
        std::string r_esc = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_esc.size()) + "\r\n\r\n" + b_esc);
        CHECK(r_esc.find("HTTP/1.1 400 Bad Request") == 0,
              "Invalid JSON escape \\x was not rejected: %s", r_esc.c_str());
    }

    // 5. /v1/messages without cache_control, with a prompt long enough (256 tokens) for the automatic N-1 snapshot,
    //    must report cache_creation_input_tokens == 0 and the full input_tokens.
    {
        std::string long_user;
        for (int k = 0; k < 100; ++k) long_user += "hello ";
        Json::Object umsg; umsg["role"] = "user"; umsg["content"] = long_user;
        Json::Array msgs; msgs.push_back(Json(std::move(umsg)));
        Json::Object body_o;
        body_o["model"] = "tiny-qwen38";
        body_o["max_tokens"] = 4;
        body_o["temperature"] = 0.0;
        body_o["messages"] = std::move(msgs);
        std::string body_s = Json(std::move(body_o)).dump();
        std::string r = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(body_s.size()) + "\r\n\r\n" + body_s);
        CHECK(r.find("HTTP/1.1 200 OK") == 0, "Anthropic non-stream failed: %s", r.c_str());
        size_t sep = r.find("\r\n\r\n");
        CHECK(sep != std::string::npos, "Missing HTTP header/body separator");
        Json resp_j = parse_json(r.substr(sep + 4));
        const int64_t in_toks = resp_j["usage"]["input_tokens"].as_int(-1);
        const int64_t cc_toks = resp_j["usage"]["cache_creation_input_tokens"].as_int(-1);
        CHECK(in_toks > 100 && cc_toks == 0,
              "Anthropic usage without cache_control wrong: input_tokens=%lld, cache_creation_input_tokens=%lld",
              static_cast<long long>(in_toks), static_cast<long long>(cc_toks));
    }

    // 6. SSE streaming on /v1/messages through AsyncSseWriter.
    {
        std::string b = R"({"model":"tiny-qwen38","max_tokens":4,"temperature":0.0,"stream":true,"messages":[{"role":"user","content":"hello world"}]})";
        std::string r = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b.size()) + "\r\n\r\n" + b);
        CHECK(r.find("HTTP/1.1 200 OK") == 0 &&
              r.find("event: message_start") != std::string::npos &&
              r.find("event: message_stop") != std::string::npos,
              "Anthropic SSE AsyncSseWriter stream failed: %s", r.c_str());
    }

    // 7. Host header validation (missing HTTP/1.1 Host, duplicate Host, authority injection, DNS rebinding).
    {
        std::string r_miss = send_http("GET /health HTTP/1.1\r\n\r\n");
        CHECK(r_miss.find("HTTP/1.1 400 Bad Request") == 0,
              "Missing HTTP/1.1 Host was not rejected with 400: %s", r_miss.c_str());

        std::string r_dup = send_http("GET /health HTTP/1.1\r\nHost: localhost\r\nHost: localhost\r\n\r\n");
        CHECK(r_dup.find("HTTP/1.1 400 Bad Request") == 0,
              "Duplicate Host was not rejected with 400: %s", r_dup.c_str());

        std::string r_at = send_http("GET /health HTTP/1.1\r\nHost: localhost@evil.com\r\n\r\n");
        CHECK(r_at.find("HTTP/1.1 400 Bad Request") == 0,
              "Host with userinfo '@' was not rejected with 400: %s", r_at.c_str());

        std::string r_rebind = send_http("GET /health HTTP/1.1\r\nHost: evil.com\r\n\r\n");
        CHECK(r_rebind.find("HTTP/1.1 403 Forbidden") == 0,
              "Foreign Host on loopback was not rejected with 403: %s", r_rebind.c_str());
    }

    // 8. Origin validation (spoofed userinfo, IPv6 trailing garbage, duplicate Origin) & CORS header sanitization.
    {
        std::string r_o1 = send_http(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost@evil.com\r\n\r\n");
        CHECK(r_o1.find("HTTP/1.1 403 Forbidden") == 0,
              "Spoofed Origin localhost@evil.com was not rejected with 403: %s", r_o1.c_str());

        std::string r_o2 = send_http(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: http://[::1]evil.com\r\n\r\n");
        CHECK(r_o2.find("HTTP/1.1 403 Forbidden") == 0,
              "Spoofed Origin [::1]evil.com was not rejected with 403: %s", r_o2.c_str());

        std::string r_odup = send_http(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
            "Origin: http://evil.com\r\n\r\n");
        CHECK(r_odup.find("HTTP/1.1 400 Bad Request") == 0,
              "Duplicate Origin was not rejected with 400: %s", r_odup.c_str());

        std::string r_opt = send_http(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
            "Access-Control-Request-Headers: Content-Type, Bad Header, X-Custom\r\n\r\n");
        CHECK(r_opt.find("HTTP/1.1 204 No Content") == 0 &&
              r_opt.find("Access-Control-Allow-Headers: Content-Type, X-Custom\r\n") != std::string::npos,
              "OPTIONS CORS header sanitization failed: %s", r_opt.c_str());
    }

    // 9. Pre-body auth: unauthenticated POST with Expect: 100-continue must get 401 without 100 Continue or body read.
    {
        ServerConfig auth_cfg = scfg;
        auth_cfg.api_key = "test-secret-token";
        std::string r_unauth = send_http_cfg(
            auth_cfg,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Expect: 100-continue\r\nContent-Length: 1024\r\n\r\n");
        CHECK(r_unauth.find("HTTP/1.1 401 Unauthorized") == 0 &&
              r_unauth.find("100 Continue") == std::string::npos,
              "Unauthenticated Expect: 100-continue did not fail pre-body with 401: %s", r_unauth.c_str());
    }

    // 10. Invalid reasoning_effort / effort must be rejected with 400 Bad Request.
    {
        std::string b_oai = R"({"model":"tiny-qwen38","reasoning_effort":"bogus","messages":[{"role":"user","content":"hi"}]})";
        std::string r_oai = send_http(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_oai.size()) + "\r\n\r\n" + b_oai);
        CHECK(r_oai.find("HTTP/1.1 400 Bad Request") == 0,
              "Invalid OpenAI reasoning_effort was not rejected: %s", r_oai.c_str());

        std::string b_anth = R"({"model":"tiny-qwen38","max_tokens":4,"effort":"bogus","messages":[{"role":"user","content":"hi"}]})";
        std::string r_anth = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_anth.size()) + "\r\n\r\n" + b_anth);
        CHECK(r_anth.find("HTTP/1.1 400 Bad Request") == 0,
              "Invalid Anthropic effort was not rejected: %s", r_anth.c_str());
    }

    // 11. ServerConfig::default_effort is applied when OpenAI chat request omits reasoning_effort.
    {
        std::string b = R"({"model":"tiny-qwen38","max_tokens":2,"temperature":0.0,"messages":[{"role":"user","content":"hello world"}]})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                          std::to_string(b.size()) + "\r\n\r\n" + b;

        ServerConfig cfg_none = scfg;
        cfg_none.default_effort = "none";
        std::string r_none = send_http_cfg(cfg_none, req);
        CHECK(r_none.find("HTTP/1.1 200 OK") == 0, "default_effort=none failed: %s", r_none.c_str());
        size_t s_none = r_none.find("\r\n\r\n");
        CHECK(s_none != std::string::npos, "Missing body separator for default_effort=none");
        int64_t ptok_none = parse_json(r_none.substr(s_none + 4))["usage"]["prompt_tokens"].as_int(-1);

        ServerConfig cfg_med = scfg;
        cfg_med.default_effort = "medium";
        std::string r_med = send_http_cfg(cfg_med, req);
        CHECK(r_med.find("HTTP/1.1 200 OK") == 0, "default_effort=medium failed: %s", r_med.c_str());
        size_t s_med = r_med.find("\r\n\r\n");
        CHECK(s_med != std::string::npos, "Missing body separator for default_effort=medium");
        int64_t ptok_med = parse_json(r_med.substr(s_med + 4))["usage"]["prompt_tokens"].as_int(-1);

        std::vector<ChatMessage> cms{ChatMessage{"user", "hello world", {}, {}, {}, {}, {}}};
        const int64_t exp_none = static_cast<int64_t>(tok.encode_chat_template(cms, true, "none").size());
        const int64_t exp_med  = static_cast<int64_t>(tok.encode_chat_template(cms, true, "medium").size());
        CHECK(exp_none != exp_med, "Synthetic chat template should differ between effort none and medium");
        CHECK(ptok_none == exp_none && ptok_med == exp_med,
              "default_effort mismatch: none=%lld (exp %lld), med=%lld (exp %lld)",
              static_cast<long long>(ptok_none), static_cast<long long>(exp_none),
              static_cast<long long>(ptok_med), static_cast<long long>(exp_med));
    }

    // 12. Multi-request HTTP/1.1 Keep-Alive over one socket (sequential + pipelined + Connection: close).
    {
        int fds[2] = {-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair failed for keep-alive test");
        std::thread srv_thr([&]() {
            serve_single_http_connection(m, tok, scfg, fds[0], /*allow_keep_alive=*/true);
        });

        auto send_raw = [&](const std::string& s) {
            size_t off = 0;
            while (off < s.size()) {
                ssize_t w = ::send(fds[1], s.data() + off, s.size() - off, 0);
                if (w <= 0) break;
                off += static_cast<size_t>(w);
            }
        };
        std::string rx_buf;
        auto read_one_http_resp = [&]() -> std::string {
            while (rx_buf.find("\r\n\r\n") == std::string::npos) {
                char tmp[4096];
                ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
                if (r <= 0) break;
                rx_buf.append(tmp, static_cast<size_t>(r));
            }
            const size_t sep = rx_buf.find("\r\n\r\n");
            if (sep == std::string::npos) return {};
            size_t cl = 0;
            const std::string hdrs = rx_buf.substr(0, sep);
            const size_t cl_pos = hdrs.find("Content-Length:");
            if (cl_pos != std::string::npos) {
                cl = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
            }
            const size_t total = sep + 4 + cl;
            while (rx_buf.size() < total) {
                char tmp[4096];
                ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
                if (r <= 0) break;
                rx_buf.append(tmp, static_cast<size_t>(r));
            }
            std::string one = rx_buf.substr(0, std::min(total, rx_buf.size()));
            rx_buf.erase(0, one.size());
            return one;
        };

        // Request 1: GET /health (HTTP/1.1 default keep-alive)
        send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        std::string ka1 = read_one_http_resp();
        CHECK(ka1.find("HTTP/1.1 200 OK") == 0 &&
              ka1.find("Connection: keep-alive\r\n") != std::string::npos,
              "Keep-Alive req 1 (/health) failed: %s", ka1.c_str());

        // Requests 2 & 3 pipelined over the SAME socket: GET /v1/models + POST /v1/chat/completions
        std::string b_ka = R"({"model":"tiny-qwen38","max_tokens":2,"temperature":0.0,"messages":[{"role":"user","content":"hi"}]})";
        send_raw("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                 std::to_string(b_ka.size()) + "\r\n\r\n" + b_ka);
        std::string ka2 = read_one_http_resp();
        std::string ka3 = read_one_http_resp();
        CHECK(ka2.find("HTTP/1.1 200 OK") == 0 &&
              ka2.find("Connection: keep-alive\r\n") != std::string::npos &&
              ka2.find("tiny-qwen38") != std::string::npos,
              "Keep-Alive req 2 (/v1/models) failed: %s", ka2.c_str());
        CHECK(ka3.find("HTTP/1.1 200 OK") == 0 &&
              ka3.find("Connection: keep-alive\r\n") != std::string::npos &&
              ka3.find("chat.completion") != std::string::npos,
              "Keep-Alive req 3 (/v1/chat/completions) failed: %s", ka3.c_str());

        // Request 4: Connection: close terminates the socket cleanly.
        send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        std::string ka4 = read_one_http_resp();
        CHECK(ka4.find("HTTP/1.1 200 OK") == 0 &&
              ka4.find("Connection: close\r\n") != std::string::npos,
              "Keep-Alive req 4 (Connection: close) failed: %s", ka4.c_str());
        char eof_ch = 0;
        CHECK(::recv(fds[1], &eof_ch, 1, 0) == 0, "Server did not close socket after Connection: close");
        ::close(fds[1]);
        srv_thr.join();
    }

    // 13. Unsupported tool_choice modes must return honest 400 Bad Request (never silently ignore).
    {
        std::string b_req = R"({"model":"tiny-qwen38","tool_choice":"required","tools":[{"type":"function","function":{"name":"ls","parameters":{}}}],"messages":[{"role":"user","content":"hi"}]})";
        std::string r_req = send_http(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_req.size()) + "\r\n\r\n" + b_req);
        CHECK(r_req.find("HTTP/1.1 400 Bad Request") == 0,
              "OpenAI tool_choice='required' was not rejected with 400: %s", r_req.c_str());

        std::string b_miss = R"({"model":"tiny-qwen38","tool_choice":{"type":"function","function":{"name":"nope"}},"tools":[{"type":"function","function":{"name":"ls","parameters":{}}}],"messages":[{"role":"user","content":"hi"}]})";
        std::string r_miss = send_http(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_miss.size()) + "\r\n\r\n" + b_miss);
        CHECK(r_miss.find("HTTP/1.1 400 Bad Request") == 0,
              "OpenAI undeclared forced tool_choice was not rejected with 400: %s", r_miss.c_str());

        std::string b_any = R"({"model":"tiny-qwen38","max_tokens":4,"tool_choice":{"type":"any"},"tools":[{"name":"ls","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]})";
        std::string r_any = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_any.size()) + "\r\n\r\n" + b_any);
        CHECK(r_any.find("HTTP/1.1 400 Bad Request") == 0,
              "Anthropic tool_choice.type='any' was not rejected with 400: %s", r_any.c_str());

        std::string b_amiss = R"({"model":"tiny-qwen38","max_tokens":4,"tool_choice":{"type":"tool","name":"nope"},"tools":[{"name":"ls","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]})";
        std::string r_amiss = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_amiss.size()) + "\r\n\r\n" + b_amiss);
        CHECK(r_amiss.find("HTTP/1.1 400 Bad Request") == 0,
              "Anthropic undeclared tool_choice.name was not rejected with 400: %s", r_amiss.c_str());
    }

    std::printf("    HTTP server (health, Keep-Alive, tool_choice 400, Host/Origin/CORS, pre-body auth, effort, chunk smuggling, SSE) OK\n");
    return true;
}

// ============================================================================
// Test 9: Synthetic Qwen4 + DFlash 2 end-to-end (PLD parity, seen-mask penalty
// forwarding, and verify_linear_block)
// ============================================================================

struct TinyQ4Cfg {
    static constexpr int D      = 2048;
    static constexpr int HC     = 4;
    static constexpr int R      = 256;
    static constexpr int E      = 64;
    static constexpr int K      = 4;
    static constexpr int INTER  = 512;
    static constexpr int SI     = 512;
    static constexpr int LAYERS = 4;     // 3 GDN (0,1,2) + 1 Attn (3)
    static constexpr int HK     = 4;
    static constexpr int HV     = 8;
    static constexpr int DK     = 128;
    static constexpr int DV     = 128;
    static constexpr int CONV_C = 2 * HK * DK + HV * DV; // 2048
    static constexpr int HQ     = 4;
    static constexpr int HKV    = 1;
    static constexpr int DH     = 256;
    static constexpr int IH     = 4;
    static constexpr int ID     = 128;
    static constexpr int VOCAB  = 2048;
    static constexpr int EOS    = 2044;
    // Tiny DFlash 2
    static constexpr int DF_LAYERS = 2;
    static constexpr int DF_BLOCK  = 8;
    static constexpr int DF_WIN    = 256;
    static constexpr int DF_HQ     = 16;
    static constexpr int DF_HKV    = 2;
    static constexpr int DF_DH     = 128;
    static constexpr int DF_GS     = 64;
    static constexpr int DF_RANK   = 64;
    static constexpr int DF_TOPK   = 16;
    static constexpr int DF_MASK   = 2045;
};

static void build_synthetic_qwen4_and_dflash2(const std::string& q4_dir, const std::string& df_dir) {
    fs::create_directories(q4_dir);
    fs::create_directories(df_dir);
    uint64_t rng = 0x51774D0DE1D5F1A5ull;
    auto rand_bf16 = [&](size_t n, float mag) {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 32767.5f - 1.0f;
            out[i] = f32_to_bf16(u * mag);
        }
        return out;
    };
    auto ones_bf16 = [&](size_t n, float val = 1.0f) {
        return std::vector<uint16_t>(n, f32_to_bf16(val));
    };

    // 1. Target Qwen4 config + weights
    {
        std::ofstream cf(q4_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"model_type\": \"qwen4\",\n"
           << "  \"hidden_size\": " << TinyQ4Cfg::D << ",\n"
           << "  \"hc_count\": " << TinyQ4Cfg::HC << ",\n"
           << "  \"hc_lowrank\": " << TinyQ4Cfg::R << ",\n"
           << "  \"num_experts\": " << TinyQ4Cfg::E << ",\n"
           << "  \"num_experts_per_tok\": " << TinyQ4Cfg::K << ",\n"
           << "  \"moe_intermediate_size\": " << TinyQ4Cfg::INTER << ",\n"
           << "  \"shared_expert_intermediate_size\": " << TinyQ4Cfg::SI << ",\n"
           << "  \"num_hidden_layers\": " << TinyQ4Cfg::LAYERS << ",\n"
           << "  \"full_attention_interval\": 4,\n"
           << "  \"linear_num_key_heads\": " << TinyQ4Cfg::HK << ",\n"
           << "  \"linear_num_value_heads\": " << TinyQ4Cfg::HV << ",\n"
           << "  \"linear_key_head_dim\": " << TinyQ4Cfg::DK << ",\n"
           << "  \"linear_value_head_dim\": " << TinyQ4Cfg::DV << ",\n"
           << "  \"linear_conv_kernel_dim\": 4,\n"
           << "  \"num_attention_heads\": " << TinyQ4Cfg::HQ << ",\n"
           << "  \"num_key_value_heads\": " << TinyQ4Cfg::HKV << ",\n"
           << "  \"head_dim\": " << TinyQ4Cfg::DH << ",\n"
           << "  \"partial_rotary_factor\": 0.25,\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"output_gate_type\": \"sigmoid\",\n"
           << "  \"indexer_n_heads\": " << TinyQ4Cfg::IH << ",\n"
           << "  \"indexer_kv_heads\": 1,\n"
           << "  \"indexer_head_dim\": " << TinyQ4Cfg::ID << ",\n"
           << "  \"indexer_compress_ratio\": 4,\n"
           << "  \"indexer_budget\": 2048,\n"
           << "  \"vocab_size\": " << TinyQ4Cfg::VOCAB << ",\n"
           << "  \"max_position_embeddings\": 4096,\n"
           << "  \"eos_token_id\": [" << TinyQ4Cfg::EOS << "],\n"
           << "  \"tie_word_embeddings\": false,\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        SyntheticSafetensorsWriter w;
        const int K_HC = TinyQ4Cfg::HC * TinyQ4Cfg::D;
        w.add_q4_linear("model.embed_tokens", TinyQ4Cfg::VOCAB, TinyQ4Cfg::D, rng, 0.05f);
        w.add_q4_linear("lm_head", TinyQ4Cfg::VOCAB, TinyQ4Cfg::D, rng, 0.05f);
        w.add_bf16("model.hyper_connection_mixer.hc_norm.weight", {K_HC}, ones_bf16(K_HC));
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_down", TinyQ4Cfg::R, K_HC, rng, 0.01f);
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_up", K_HC, TinyQ4Cfg::R, rng, 0.01f);

        for (int i = 0; i < TinyQ4Cfg::LAYERS; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
                const std::string hp = p + sub;
                w.add_bf16(hp + ".hc_norm.weight", {K_HC}, ones_bf16(K_HC));
                w.add_q4_linear(hp + ".input_mix_weight_down", TinyQ4Cfg::R + TinyQ4Cfg::HC, K_HC, rng, 0.01f);
                w.add_q4_linear(hp + ".input_mix_weight_up", K_HC, TinyQ4Cfg::R, rng, 0.01f);
            }
            const std::string mp = p + ".mlp";
            w.add_bf16(mp + ".gate.weight", {TinyQ4Cfg::E, TinyQ4Cfg::D}, rand_bf16(TinyQ4Cfg::E * TinyQ4Cfg::D, 0.05f));
            w.add_q4_switch(mp + ".switch_mlp.gate_proj", TinyQ4Cfg::E, TinyQ4Cfg::INTER, TinyQ4Cfg::D, rng, 0.003f);
            w.add_q4_switch(mp + ".switch_mlp.up_proj",   TinyQ4Cfg::E, TinyQ4Cfg::INTER, TinyQ4Cfg::D, rng, 0.003f);
            w.add_q4_switch(mp + ".switch_mlp.down_proj", TinyQ4Cfg::E, TinyQ4Cfg::D, TinyQ4Cfg::INTER, rng, 0.003f);
            w.add_q4_linear(mp + ".shared_expert.gate_proj", TinyQ4Cfg::SI, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert.up_proj",   TinyQ4Cfg::SI, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert.down_proj", TinyQ4Cfg::D, TinyQ4Cfg::SI, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert_gate", 1, TinyQ4Cfg::D, rng, 0.02f);

            if (i < TinyQ4Cfg::LAYERS - 1) {
                const std::string gp = p + ".linear_attn";
                w.add_q4_linear(gp + ".in_proj_qkv", TinyQ4Cfg::CONV_C, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_z",   TinyQ4Cfg::HV * TinyQ4Cfg::DV, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_a",   TinyQ4Cfg::HV, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_b",   TinyQ4Cfg::HV, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(gp + ".out_proj",    TinyQ4Cfg::D, TinyQ4Cfg::HV * TinyQ4Cfg::DV, rng, 0.012f);
                w.add_bf16(gp + ".conv1d.weight", {TinyQ4Cfg::CONV_C, 4, 1}, rand_bf16(TinyQ4Cfg::CONV_C * 4, 0.1f));
                w.add_bf16(gp + ".A_log",         {TinyQ4Cfg::HV}, ones_bf16(TinyQ4Cfg::HV, -1.0f));
                w.add_bf16(gp + ".dt_bias",       {TinyQ4Cfg::HV}, ones_bf16(TinyQ4Cfg::HV, -1.0f));
                w.add_bf16(gp + ".norm.weight",   {TinyQ4Cfg::DV}, ones_bf16(TinyQ4Cfg::DV));
            } else {
                const std::string ap = p + ".self_attn";
                w.add_q4_linear(ap + ".q_proj", 2 * TinyQ4Cfg::HQ * TinyQ4Cfg::DH, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(ap + ".k_proj", TinyQ4Cfg::HKV * TinyQ4Cfg::DH, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(ap + ".v_proj", TinyQ4Cfg::HKV * TinyQ4Cfg::DH, TinyQ4Cfg::D, rng, 0.012f);
                w.add_q4_linear(ap + ".o_proj", TinyQ4Cfg::D, TinyQ4Cfg::HQ * TinyQ4Cfg::DH, rng, 0.012f);
                w.add_bf16(ap + ".q_norm.weight", {TinyQ4Cfg::DH}, ones_bf16(TinyQ4Cfg::DH));
                w.add_bf16(ap + ".k_norm.weight", {TinyQ4Cfg::DH}, ones_bf16(TinyQ4Cfg::DH));
                w.add_q4_linear(ap + ".indexer.index_qk_proj", (TinyQ4Cfg::IH + 1) * TinyQ4Cfg::ID, TinyQ4Cfg::D, rng, 0.012f);
                w.add_bf16(ap + ".indexer.q_layernorm.weight", {TinyQ4Cfg::ID}, ones_bf16(TinyQ4Cfg::ID));
                w.add_bf16(ap + ".indexer.k_layernorm.weight", {TinyQ4Cfg::ID}, ones_bf16(TinyQ4Cfg::ID));
            }
        }
        w.write_to(q4_dir + "/model.safetensors");
    }

    // 2. Tiny native-Q4 DFlash 2 config + weights
    {
        std::ofstream cf(df_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"num_hidden_layers\": " << TinyQ4Cfg::DF_LAYERS << ",\n"
           << "  \"hidden_size\": " << TinyQ4Cfg::D << ",\n"
           << "  \"intermediate_size\": " << TinyQ4Cfg::D << ",\n"
           << "  \"num_attention_heads\": " << TinyQ4Cfg::DF_HQ << ",\n"
           << "  \"num_key_value_heads\": " << TinyQ4Cfg::DF_HKV << ",\n"
           << "  \"head_dim\": " << TinyQ4Cfg::DF_DH << ",\n"
           << "  \"vocab_size\": " << TinyQ4Cfg::VOCAB << ",\n"
           << "  \"sliding_window\": " << TinyQ4Cfg::DF_WIN << ",\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"block_size\": " << TinyQ4Cfg::DF_BLOCK << ",\n"
           << "  \"dflash_config\": {\n"
           << "    \"target_layer_ids\": [1, 2],\n"
           << "    \"mask_token_id\": " << TinyQ4Cfg::DF_MASK << ",\n"
           << "    \"is_causal\": true,\n"
           << "    \"conv_kernel_size\": 2,\n"
           << "    \"conv_group_size\": " << TinyQ4Cfg::DF_GS << ",\n"
           << "    \"selector_rank\": " << TinyQ4Cfg::DF_RANK << ",\n"
           << "    \"selector_top_k\": " << TinyQ4Cfg::DF_TOPK << "\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        SyntheticSafetensorsWriter w;
        const int g_dyn = 2 * 2 * (TinyQ4Cfg::D / TinyQ4Cfg::DF_GS); // 64
        w.add_bf16("candidate_selector.predecessor_codebook", {TinyQ4Cfg::VOCAB, TinyQ4Cfg::DF_RANK},
                   rand_bf16(TinyQ4Cfg::VOCAB * TinyQ4Cfg::DF_RANK, 0.05f));
        w.add_bf16("candidate_selector.successor_codebook", {TinyQ4Cfg::VOCAB, TinyQ4Cfg::DF_RANK},
                   rand_bf16(TinyQ4Cfg::VOCAB * TinyQ4Cfg::DF_RANK, 0.05f));
        w.add_bf16("candidate_selector.hidden_projection.weight", {TinyQ4Cfg::DF_RANK, TinyQ4Cfg::D},
                   rand_bf16(TinyQ4Cfg::DF_RANK * TinyQ4Cfg::D, 0.05f));
        w.add_bf16("hidden_norm.weight", {TinyQ4Cfg::D}, ones_bf16(TinyQ4Cfg::D));
        w.add_bf16("norm.weight",        {TinyQ4Cfg::D}, ones_bf16(TinyQ4Cfg::D));
        w.add_q4_linear("fc", TinyQ4Cfg::D, 2 * TinyQ4Cfg::D, rng, 0.012f);
        for (int l = 0; l < TinyQ4Cfg::DF_LAYERS; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            w.add_bf16(lp + "input_layernorm.weight",          {TinyQ4Cfg::D}, ones_bf16(TinyQ4Cfg::D));
            w.add_bf16(lp + "post_attention_layernorm.weight", {TinyQ4Cfg::D}, ones_bf16(TinyQ4Cfg::D));
            w.add_bf16(lp + "self_attn.q_norm.weight",         {TinyQ4Cfg::DF_DH}, ones_bf16(TinyQ4Cfg::DF_DH));
            w.add_bf16(lp + "self_attn.k_norm.weight",         {TinyQ4Cfg::DF_DH}, ones_bf16(TinyQ4Cfg::DF_DH));
            w.add_bf16(lp + "attention_conv.base_kernel",      {2, 2, TinyQ4Cfg::D}, ones_bf16(4 * TinyQ4Cfg::D, 0.25f));
            w.add_bf16(lp + "mlp_conv.base_kernel",            {2, 2, TinyQ4Cfg::D}, ones_bf16(4 * TinyQ4Cfg::D, 0.25f));
            w.add_q4_linear(lp + "attention_conv.kernel_projection", g_dyn, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp_conv.kernel_projection",       g_dyn, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.q_proj", TinyQ4Cfg::DF_HQ * TinyQ4Cfg::DF_DH, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.k_proj", TinyQ4Cfg::DF_HKV * TinyQ4Cfg::DF_DH, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.v_proj", TinyQ4Cfg::DF_HKV * TinyQ4Cfg::DF_DH, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.o_proj", TinyQ4Cfg::D, TinyQ4Cfg::DF_HQ * TinyQ4Cfg::DF_DH, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.gate_proj",    TinyQ4Cfg::D, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.up_proj",      TinyQ4Cfg::D, TinyQ4Cfg::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.down_proj",    TinyQ4Cfg::D, TinyQ4Cfg::D, rng, 0.012f);
        }
        w.write_to(df_dir + "/model.safetensors");
    }
}

static bool test_qwen4_dflash2_pld_and_penalties(MetalContext& ctx, const std::string& tmp_root) {
    // 0. Sampler seen-token tracking & ABA-free instance_id / seen_epoch checks.
    {
        SamplerConfig sc{};
        sc.temperature = 0.0f;
        sc.presence_penalty = 1.5f;
        Sampler s1(sc), s2(sc);
        CHECK(s1.instance_id() != s2.instance_id(), "Sampler instance_id must be unique across instances");
        const uint64_t ep0 = s1.seen_epoch();
        s1.observe(10);
        s1.observe(20);
        s1.observe(10); // duplicate
        CHECK(s1.seen_tokens().size() == 2 && s1.seen_epoch() == ep0, "observe() should append unique tokens without bumping epoch");
        const bool added = s1.observe_reversible(30);
        CHECK(added && s1.seen_tokens().size() == 3 && s1.seen_epoch() == ep0, "observe_reversible() should append cleanly");
        s1.unobserve_reversible(30, added);
        CHECK(s1.seen_tokens().size() == 2 && s1.seen_epoch() == ep0 + 1, "unobserve_reversible() must bump seen_epoch");
        s1.reset(42);
        CHECK(s1.seen_tokens().empty() && s1.seen_epoch() == ep0 + 2, "reset() must clear seen_tokens and bump seen_epoch");
    }

    const std::string q4_dir = tmp_root + "/tiny_qwen4";
    const std::string df_dir = tmp_root + "/tiny_qwen4_df2";
    build_synthetic_qwen4_and_dflash2(q4_dir, df_dir);

    const std::vector<int> prompt = {17, 42, 105, 311, 509, 777, 888, 999, 123, 456, 789, 1011, 202, 303, 404, 505};
    constexpr int N_GEN = 44;

    // 1. Plain single-step greedy reference (no speculation).
    std::vector<int> ref_greedy;
    {
        Qwen4Model m_ref(ctx, q4_dir, 512, Qwen4AneConfig{}, /*mtp_dir=*/"off", 0, /*enable_pld=*/false, 8, /*dflash_dir=*/"off");
        int next = -1;
        m_ref.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        ref_greedy.push_back(next);
        for (int i = 1; i < N_GEN; ++i) {
            next = m_ref.forward_greedy(next);
            ref_greedy.push_back(next);
        }
    }

    // Build a suffix-cache corpus with two matching spans separated by a deliberate mismatch at index 18
    // so greedy decode triggers PLD (including k=7 -> k=15 streak escalation), drops back to DFlash 2, and
    // resumes PLD again (testing deferred DFlash KV commit in run_chunk across PLD <-> DFlash transitions).
    std::vector<int> greedy_corpus;
    greedy_corpus.insert(greedy_corpus.end(), prompt.end() - 8, prompt.end());
    for (int i = 0; i < 24; ++i) greedy_corpus.push_back((i == 18) ? ((ref_greedy[i] + 7) % 1900) : ref_greedy[i]);
    std::vector<int> greedy_corpus2;
    greedy_corpus2.insert(greedy_corpus2.end(), ref_greedy.begin() + 22, ref_greedy.begin() + 42);

    // 2. Greedy DFlash 2 (--no-pld vs PLD on): both must match ref_greedy bit-for-bit.
    auto run_greedy_spec = [&](bool enable_pld, int& out_pld_hits) -> std::vector<int> {
        Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, enable_pld, 8, df_dir);
        if (!m.has_mtp() || !m.supports_mtp_sampled()) {
            throw std::runtime_error("Qwen4 DFlash 2 must be active");
        }
        if (enable_pld) {
            m.add_suffix_corpus(greedy_corpus.data(), static_cast<int>(greedy_corpus.size()));
            m.add_suffix_corpus(greedy_corpus2.data(), static_cast<int>(greedy_corpus2.size()));
        }
        std::vector<int> out;
        int next = -1;
        m.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        out.push_back(next);
        out_pld_hits = 0;
        std::vector<int> batch;
        while (static_cast<int>(out.size()) < N_GEN) {
            const int rem = N_GEN - static_cast<int>(out.size());
            if (rem < 2) {
                next = m.forward_greedy(next);
                out.push_back(next);
                break;
            }
            m.set_max_spec_tokens(rem);
            batch.clear();
            StepStats st{};
            m.forward_mtp_greedy(next, batch, &st);
            out_pld_hits += st.pld_hits;
            for (int tok : batch) out.push_back(tok);
            next = batch.back();
        }
        return out;
    };
    int pld_off_hits = -1, pld_on_hits = -1;
    const std::vector<int> df_greedy_nopld = run_greedy_spec(false, pld_off_hits);
    const std::vector<int> df_greedy_pld   = run_greedy_spec(true, pld_on_hits);
    CHECK(df_greedy_nopld == ref_greedy, "Qwen4 DFlash2 greedy (--no-pld) diverged from plain reference");
    CHECK(df_greedy_pld == ref_greedy, "Qwen4 DFlash2+PLD greedy diverged from plain reference");
    CHECK(pld_off_hits == 0 && pld_on_hits >= 2, "Expected pld_off=0 and pld_on>=2, got off=%d on=%d",
          pld_off_hits, pld_on_hits);

    // 3. Deterministic penalized reference (temp=0, presence_penalty=1.5, repeat_penalty=1.15):
    // verifies seen_mask sync, GPU selector penalty forwarding, verify_linear_block, and PLD+penalties bit-exactly.
    SamplerConfig pen_cfg{};
    pen_cfg.temperature = 0.0f;
    pen_cfg.presence_penalty = 1.5f;
    pen_cfg.repeat_penalty = 1.15f;
    pen_cfg.seed = 123;
    std::vector<int> ref_pen;
    {
        Qwen4Model m_ref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        Sampler s(pen_cfg);
        for (int id : prompt) s.observe(id);
        const float* lg = m_ref.forward(prompt.data(), static_cast<int>(prompt.size()));
        int next = s.sample(lg, TinyQ4Cfg::VOCAB);
        ref_pen.push_back(next);
        for (int i = 1; i < N_GEN; ++i) {
            s.observe(next);
            lg = m_ref.forward(&next, 1);
            next = s.sample(lg, TinyQ4Cfg::VOCAB);
            ref_pen.push_back(next);
        }
    }
    std::vector<int> pen_corpus;
    pen_corpus.insert(pen_corpus.end(), prompt.end() - 8, prompt.end());
    pen_corpus.insert(pen_corpus.end(), ref_pen.begin(), ref_pen.begin() + 20);

    {
        // Pure DFlash 2 (PLD off) penalized bit-exact parity: exercises sync_df_seen_mask + GPU DFR_CAND_SELECT
        // + verify_linear_block with reversible observe/unobserve on every round.
        Qwen4Model m_pen_nopld(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, df_dir);
        Sampler s(pen_cfg);
        for (int id : prompt) s.observe(id);
        const float* lg = m_pen_nopld.forward(prompt.data(), static_cast<int>(prompt.size()));
        int next = s.sample(lg, TinyQ4Cfg::VOCAB);
        std::vector<int> out = {next};
        std::vector<int> batch;
        int nopld_hits = 0;
        while (static_cast<int>(out.size()) < N_GEN) {
            s.observe(next);
            const int rem = N_GEN - static_cast<int>(out.size());
            if (rem < 2) {
                lg = m_pen_nopld.forward(&next, 1);
                next = s.sample(lg, TinyQ4Cfg::VOCAB);
                out.push_back(next);
                break;
            }
            m_pen_nopld.set_max_spec_tokens(rem);
            batch.clear();
            StepStats st{};
            m_pen_nopld.forward_mtp_sampled(next, s, batch, &st);
            nopld_hits += st.pld_hits;
            for (int tok : batch) out.push_back(tok);
            next = batch.back();
        }
        CHECK(out == ref_pen && nopld_hits == 0,
              "Qwen4 DFlash2 (--no-pld) penalized (temp=0, pp=1.5, rp=1.15) diverged (pld=%d)", nopld_hits);
    }

    {
        Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir);
        m.add_suffix_corpus(pen_corpus.data(), static_cast<int>(pen_corpus.size()));
        auto run_pen_turn = [&](int& out_pld) -> std::vector<int> {
            m.reset();
            Sampler s(pen_cfg);
            for (int id : prompt) s.observe(id);
            const float* lg = m.forward(prompt.data(), static_cast<int>(prompt.size()));
            int next = s.sample(lg, TinyQ4Cfg::VOCAB);
            std::vector<int> out = {next};
            std::vector<int> batch;
            out_pld = 0;
            while (static_cast<int>(out.size()) < N_GEN) {
                s.observe(next);
                const int rem = N_GEN - static_cast<int>(out.size());
                if (rem < 2) {
                    lg = m.forward(&next, 1);
                    next = s.sample(lg, TinyQ4Cfg::VOCAB);
                    out.push_back(next);
                    break;
                }
                m.set_max_spec_tokens(rem);
                batch.clear();
                StepStats st{};
                m.forward_mtp_sampled(next, s, batch, &st);
                out_pld += st.pld_hits;
                for (int tok : batch) out.push_back(tok);
                next = batch.back();
            }
            return out;
        };
        int p1 = 0, p2 = 0;
        const std::vector<int> run1 = run_pen_turn(p1);
        const std::vector<int> run2 = run_pen_turn(p2); // tests fresh Sampler instance + seen_mask reset
        CHECK(run1 == ref_pen, "Qwen4 DFlash2+PLD penalized (temp=0, pp=1.5, rp=1.15) diverged from plain reference");
        CHECK(run2 == ref_pen, "Qwen4 DFlash2+PLD penalized second run (fresh Sampler) diverged");
        CHECK(p1 >= 1 && p2 >= 1, "Expected PLD hits on penalized runs, got p1=%d p2=%d", p1, p2);

        // 4. Stochastic Qwen4 presets: instruct (pp=1.5) and thinking (pp=0.0) repeatability + validity.
        for (float pp : {1.5f, 0.0f}) {
            SamplerConfig stoch{};
            stoch.temperature = 0.7f;
            stoch.top_p = (pp > 0.0f) ? 0.8f : 0.95f;
            stoch.top_k = 20;
            stoch.presence_penalty = pp;
            stoch.seed = 777;
            auto run_stoch = [&]() -> std::vector<int> {
                m.reset();
                Sampler s(stoch);
                for (int id : prompt) s.observe(id);
                const float* lg = m.forward(prompt.data(), static_cast<int>(prompt.size()));
                int next = s.sample(lg, TinyQ4Cfg::VOCAB);
                std::vector<int> out = {next};
                std::vector<int> batch;
                while (static_cast<int>(out.size()) < 32) {
                    s.observe(next);
                    const int rem = 32 - static_cast<int>(out.size());
                    if (rem < 2) {
                        lg = m.forward(&next, 1);
                        next = s.sample(lg, TinyQ4Cfg::VOCAB);
                        out.push_back(next);
                        break;
                    }
                    m.set_max_spec_tokens(rem);
                    batch.clear();
                    StepStats st{};
                    m.forward_mtp_sampled(next, s, batch, &st);
                    for (int tok : batch) {
                        if (tok < 0 || tok >= TinyQ4Cfg::VOCAB) return {};
                        out.push_back(tok);
                    }
                    next = batch.back();
                }
                return out;
            };
            const std::vector<int> a = run_stoch();
            const std::vector<int> b = run_stoch();
            CHECK(a.size() == 32 && a == b, "Stochastic Qwen4 DFlash2+PLD (pp=%.1f) not deterministic/valid", pp);
        }
    }
    // 5. Runtime exact-FP32 rank-2 output projection (--edit):
    // verifies: (a) s=0 matches base bit-for-bit, (b) s=1.0 drives ||B^T y||/||y|| < 1e-5 on both branch and MoE
    // outputs, (c) prefill (M=16, non-fused MoE also_h=0) matches M=1 incremental decode (fused moe.encode_inject
    // also_h=1), and (d) DFlash 2 + PLD greedy with --edit matches plain M=1 with --edit bit-for-bit.
    {
        const std::string edit_path = tmp_root + "/tiny_qwen4_edit.safetensors";
        uint64_t erng = 0xED17123456789ABCull;
        constexpr int D = TinyQ4Cfg::D;
        constexpr int R = 2;
        std::vector<std::vector<float>> bases(TinyQ4Cfg::LAYERS);
        {
            SyntheticSafetensorsWriter ew;
            const std::vector<float> s_one = {1.5f};
            for (int li = 1; li < TinyQ4Cfg::LAYERS; ++li) {
                // Orthonormal [D, 2] basis via Gram-Schmidt.
                std::vector<float> c0(D), c1(D);
                double n0 = 0.0;
                for (int d = 0; d < D; ++d) {
                    c0[d] = static_cast<float>((splitmix64(erng) & 0xFFFFu)) / 32767.5f - 1.0f;
                    c1[d] = static_cast<float>((splitmix64(erng) & 0xFFFFu)) / 32767.5f - 1.0f;
                    n0 += double(c0[d]) * c0[d];
                }
                const float inv0 = static_cast<float>(1.0 / std::sqrt(n0));
                double dot01 = 0.0;
                for (int d = 0; d < D; ++d) { c0[d] *= inv0; dot01 += double(c0[d]) * c1[d]; }
                double n1 = 0.0;
                for (int d = 0; d < D; ++d) { c1[d] -= static_cast<float>(dot01) * c0[d]; n1 += double(c1[d]) * c1[d]; }
                const float inv1 = static_cast<float>(1.0 / std::sqrt(n1));
                std::vector<float> B(size_t(D) * R);
                for (int d = 0; d < D; ++d) {
                    B[size_t(d) * R + 0] = c0[d];
                    B[size_t(d) * R + 1] = c1[d] * inv1;
                }
                bases[static_cast<size_t>(li)] = B;
                const std::string lp = "model.language_model.layers." + std::to_string(li);
                const std::string br = (li < TinyQ4Cfg::LAYERS - 1) ? ".linear_attn.out_proj.weight" : ".self_attn.o_proj.weight";
                ew.add_f32(lp + br + ".B", {D, R}, B);
                ew.add_f32(lp + br + ".s", {1}, s_one);
                ew.add_f32(lp + ".mlp.experts.down_proj.B", {D, R}, B);
                ew.add_f32(lp + ".mlp.experts.down_proj.s", {1}, s_one);
                ew.add_f32(lp + ".mlp.shared_expert.down_proj.weight.B", {D, R}, B);
                ew.add_f32(lp + ".mlp.shared_expert.down_proj.weight.s", {1}, s_one);
            }
            ew.write_to(edit_path);
        }

        // (a) s=0.0 matches base model bit-for-bit.
        std::vector<float> lg_base, lg_s0;
        {
            Qwen4Model m_base(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
            const float* p = m_base.forward(prompt.data(), static_cast<int>(prompt.size()));
            lg_base.assign(p, p + TinyQ4Cfg::VOCAB);
        }
        {
            q4m::EditOptions eo{edit_path, 0.0f};
            Qwen4Model m_s0(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off", {}, eo);
            const float* p = m_s0.forward(prompt.data(), static_cast<int>(prompt.size()));
            lg_s0.assign(p, p + TinyQ4Cfg::VOCAB);
        }
        CHECK(lg_base == lg_s0, "Runtime --edit with --edit-scale 0.0 must match base bit-for-bit");

        // (b) s=1.0 orthogonal projection drives ||B^T y|| / ||y|| < 1e-5 on dumped branch & MoE outputs.
        {
            const std::string dump_dir = tmp_root + "/q4_edit_dump";
            fs::create_directories(dump_dir);
            ::setenv("MOMETAL_QWEN4_DUMP", dump_dir.c_str(), 1);
            ::setenv("MOMETAL_QWEN4_DUMP_LAYERS", "1,3", 1);
            try {
                q4m::EditOptions eo{edit_path, 1.0f};
                Qwen4Model m_orth(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off", {}, eo);
                m_orth.forward(prompt.data(), static_cast<int>(prompt.size()));
                m_orth.forward(&prompt[0], 1); // also test M=1 fused moe.encode_inject also_h=1 path!
            } catch (...) {
                ::unsetenv("MOMETAL_QWEN4_DUMP");
                ::unsetenv("MOMETAL_QWEN4_DUMP_LAYERS");
                throw;
            }
            ::unsetenv("MOMETAL_QWEN4_DUMP");
            ::unsetenv("MOMETAL_QWEN4_DUMP_LAYERS");

            auto check_orth = [&](const std::string& file, int li, int expected_rows) -> bool {
                std::ifstream ifs(file, std::ios::binary | std::ios::ate);
                CHECK(ifs.good(), "Missing dump file %s", file.c_str());
                const size_t sz = static_cast<size_t>(ifs.tellg());
                CHECK(sz == size_t(expected_rows) * D * sizeof(float), "Unexpected dump size for %s", file.c_str());
                ifs.seekg(0);
                std::vector<float> y(size_t(expected_rows) * D);
                ifs.read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(sz));
                const auto& B = bases[static_cast<size_t>(li)];
                double max_rel = 0.0;
                for (int r = 0; r < expected_rows; ++r) {
                    const float* row = y.data() + size_t(r) * D;
                    double c0 = 0.0, c1 = 0.0, yn2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double v = row[d];
                        yn2 += v * v;
                        c0 += double(B[size_t(d) * 2 + 0]) * v;
                        c1 += double(B[size_t(d) * 2 + 1]) * v;
                    }
                    const double rel = std::sqrt((c0 * c0 + c1 * c1) / std::max(yn2, 1e-30));
                    max_rel = std::max(max_rel, rel);
                }
                CHECK(max_rel < 1e-5, "s=1.0 projection residual too large in %s: %.3e", file.c_str(), max_rel);
                return true;
            };
            // f0 = M=16 prefill (also_h=0), f1 = M=1 decode (branch + fused moe.encode_inject also_h=1)
            for (int li : {1, 3}) {
                if (!check_orth(dump_dir + "/f0_L" + std::to_string(li) + "_br_out.f32", li, static_cast<int>(prompt.size()))) return false;
                if (!check_orth(dump_dir + "/f0_L" + std::to_string(li) + "_moe_out.f32", li, static_cast<int>(prompt.size()))) return false;
                if (!check_orth(dump_dir + "/f1_L" + std::to_string(li) + "_br_out.f32", li, 1)) return false;
                if (!check_orth(dump_dir + "/f1_L" + std::to_string(li) + "_moe_out.f32", li, 1)) return false;
            }
        }

        // (c) s=1.5: M=16 prefill (non-fused MoE) vs M=1 incremental (fused MoE also_h=1) parity + DFlash2+PLD parity.
        q4m::EditOptions eo15{edit_path, std::numeric_limits<float>::quiet_NaN()};
        std::vector<float> lg_pref, lg_inc;
        std::vector<int> ref_ed;
        int am_pref = -1, am_inc = -1;
        {
            Qwen4Model m_ed(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off", {}, eo15);
            const float* p = m_ed.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pref);
            lg_pref.assign(p, p + TinyQ4Cfg::VOCAB);
            ref_ed.push_back(am_pref);
            int cur = am_pref;
            for (int i = 1; i < 20; ++i) { cur = m_ed.forward_greedy(cur); ref_ed.push_back(cur); }

            m_ed.reset();
            const float* q = nullptr;
            for (size_t i = 0; i < prompt.size(); ++i) q = m_ed.forward(&prompt[i], 1, &am_inc);
            lg_inc.assign(q, q + TinyQ4Cfg::VOCAB);
        }
        float diff_base = 0.0f, diff_pi = 0.0f;
        for (int v = 0; v < TinyQ4Cfg::VOCAB; ++v) {
            diff_base = std::max(diff_base, std::fabs(lg_pref[v] - lg_base[v]));
            diff_pi   = std::max(diff_pi,   std::fabs(lg_pref[v] - lg_inc[v]));
        }
        CHECK(diff_base > 0.05f, "Expected runtime edit s=1.5 to measurably shift logits (diff=%.6f)", diff_base);
        CHECK(am_pref == am_inc && diff_pi < 0.05f,
              "Runtime edit M=16 prefill vs M=1 fused-MoE decode diverged: am=%d/%d diff=%.5f", am_pref, am_inc, diff_pi);

        // (d) DFlash 2 + PLD greedy with runtime edit matches plain M=1 with runtime edit bit-for-bit.
        {
            Qwen4Model m_df_ed(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir, {}, eo15);
            std::vector<int> ed_corp(prompt.end() - 8, prompt.end());
            ed_corp.insert(ed_corp.end(), ref_ed.begin(), ref_ed.begin() + 14);
            m_df_ed.add_suffix_corpus(ed_corp.data(), static_cast<int>(ed_corp.size()));
            int next = -1;
            m_df_ed.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
            std::vector<int> got = {next};
            std::vector<int> batch;
            int hits = 0;
            while (static_cast<int>(got.size()) < 20) {
                const int rem = 20 - static_cast<int>(got.size());
                if (rem < 2) { next = m_df_ed.forward_greedy(next); got.push_back(next); break; }
                m_df_ed.set_max_spec_tokens(rem);
                batch.clear();
                StepStats st{};
                m_df_ed.forward_mtp_greedy(next, batch, &st);
                hits += st.pld_hits;
                for (int tok : batch) got.push_back(tok);
                next = batch.back();
            }
            CHECK(got == ref_ed && hits >= 1, "Runtime edit + DFlash2 + PLD greedy diverged (pld=%d)", hits);
        }
    }

    std::printf("  [OK] Qwen4 DFlash2+PLD+Edit: greedy/penalized bit-exact (pld=%d), runtime edit s=1.0 orth (<1e-5) & s=1.5 parity OK\n",
                pld_on_hits);
    return true;
}

static bool test_model_rewind_to_parity(MetalContext& ctx, const std::string& model_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/256);

    const std::vector<int> prefix = {3, 17, 42, 91, 105, 7, 256, 300, 12, 88, 19, 64};
    const std::vector<int> branch_a = {501, 502, 503, 504};
    const std::vector<int> branch_b = {77, 88, 99};

    m.forward(prefix.data(), static_cast<int>(prefix.size()));
    CHECK(m.position() == static_cast<int>(prefix.size()), "Unexpected pos after prefix");
    CHECK(m.save_ram_snapshot(prefix), "save_ram_snapshot failed");
    CHECK(m.rewind_to(m.position()), "rewind_to(current pos) must succeed as no-op");
    CHECK(!m.rewind_to(-1) && !m.rewind_to(m.position() + 1), "rewind_to out-of-range must fail");

    m.forward(branch_a.data(), static_cast<int>(branch_a.size()));
    CHECK(m.position() == static_cast<int>(prefix.size() + branch_a.size()), "Unexpected pos after branch_a");
    CHECK(!m.rewind_to(static_cast<int>(prefix.size()) + 2),
          "Unsnapshotted GDN rewind must return false instead of corrupting state");

    CHECK(m.rewind_to(static_cast<int>(prefix.size())), "Snapshotted rewind_to(prefix) failed");
    CHECK(m.position() == static_cast<int>(prefix.size()), "Position mismatch after rewind_to");
    int am_rewound = -1;
    const float* lg_rw = m.forward(branch_b.data(), static_cast<int>(branch_b.size()), &am_rewound);
    std::vector<float> v_rw(lg_rw, lg_rw + TinyCfg::VOCAB);

    CHECK(m.rewind_to(0) && m.position() == 0, "rewind_to(0) must reset position to 0");
    m.forward(prefix.data(), static_cast<int>(prefix.size()));
    int am_ref = -1;
    const float* lg_ref = m.forward(branch_b.data(), static_cast<int>(branch_b.size()), &am_ref);
    float max_diff = 0.0f;
    for (int i = 0; i < TinyCfg::VOCAB; ++i) {
        max_diff = std::max(max_diff, std::fabs(v_rw[static_cast<size_t>(i)] - lg_ref[i]));
    }
    CHECK(am_rewound == am_ref && max_diff < 1e-4f,
          "rewind_to logit parity mismatch: am %d vs %d, max_diff=%.6f", am_rewound, am_ref, max_diff);
    std::printf("    rewind_to(snapshot/0/noop/refusal) parity exact: max_diff=%.6f\n", max_diff);
    return true;
}

int main() {
    std::printf("=== End-to-End Synthetic Qwen3.8 Engine Suite ===\n");
    TempDirGuard tmp;
    char tmpl[] = "/tmp/mometal_e2e_XXXXXX";
    char* created = ::mkdtemp(tmpl);
    if (!created) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    tmp.path = created;
    const std::string model_dir = tmp.path + "/tiny_qwen38";
    const std::string cache_dir = tmp.path + "/cache";
    const std::string tile_dir  = tmp.path + "/tile_cache";
    fs::create_directories(model_dir);
    fs::create_directories(cache_dir);
    fs::create_directories(tile_dir);
    ::setenv("MOMETAL_TILE_CACHE_DIR", tile_dir.c_str(), 1);

    auto run_test = [&](const char* name, std::function<bool()> fn) {
        std::printf("[RUN ] %s\n", name);
        std::fflush(stdout);
        try {
            if (fn()) {
                std::printf("[PASS] %s\n", name);
                ++g_passed;
            } else {
                std::printf("[FAIL] %s\n", name);
                ++g_failed;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "  [FAIL] Exception in %s: %s\n", name, ex.what());
            ++g_failed;
        }
    };

    @autoreleasepool {
        build_synthetic_qwen38_dir(model_dir);
        MetalContext ctx;
        std::printf("Device: %s\n", ctx.device_name().c_str());

        run_test("1. KV16/KV8/KV4 prefill vs incremental M=1 decode parity", [&]() {
            return test_kv_prefill_vs_decode_parity(ctx, model_dir);
        });
        run_test("2. RAM snapshot & MICACHE3 disk save/restore fork parity", [&]() {
            return test_ram_snapshot_and_disk_micache3(ctx, model_dir, cache_dir);
        });
        run_test("3. Bundled 1-layer MTP greedy + sampled speculative + BitScreen", [&]() {
            return test_mtp_speculative_and_bitscreen(ctx, model_dir);
        });
        run_test("4. Quest sparse KV (3300 tok) + mid-prefill cancel/resume", [&]() {
            return test_quest_sparse_and_prefill_cancel(ctx, model_dir);
        });
        run_test("5. Native Tokenizer E2E (round-trip, NFC, chat template, breakpoints)", [&]() {
            return test_tokenizer_e2e(model_dir);
        });
        run_test("6. MICACHE3 tamper rejection, weight fingerprint, and reset() determinism", [&]() {
            return test_cache_integrity_and_reset_determinism(ctx, model_dir, tmp.path);
        });
        run_test("7. ANE builder partial-build guard & pack fingerprint verification", [&]() {
            return test_ane_builder_and_pack_verification(model_dir, tmp.path);
        });
        run_test("8. HTTP server protocol, chunked framing, Anthropic usage, and AsyncSseWriter SSE", [&]() {
            return test_http_server_protocol_and_sse(ctx, model_dir);
        });
        run_test("9. Qwen4 DFlash 2 + PLD parity, seen-mask penalty forwarding, and verify_linear_block", [&]() {
            return test_qwen4_dflash2_pld_and_penalties(ctx, tmp.path);
        });
        run_test("10. Model::rewind_to() exact snapshot rollback, reset, and unsnapshotted GDN guard", [&]() {
            return test_model_rewind_to_parity(ctx, model_dir);
        });
    }

    std::printf("=== E2E Synthetic Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
