// CLI flag definitions, usage printer, strict numeric parsers, and argument validator.
#pragma once

#include "model_spec.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "version.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mi {

inline void print_version() {
    std::fprintf(stdout, "mometal %s (%s)\n", mometal_version(), mometal_git_hash());
}

inline void print_usage() {
    std::fprintf(stderr,
        "mometal - C++20/Metal/ANE inference engine for Apple Silicon\n\n"
        "Usage:\n"
        "  mometal serve     [<model>] [--model <dir|org/repo|alias>] [--host 127.0.0.1] [--port 8089] [options]\n"
        "  mometal run       [<model>] [--model <dir|org/repo|alias>] --prompt <text> [options]\n"
        "  mometal chat      [<model>] [--model <dir|org/repo|alias>] [options]\n"
        "  mometal bench     [<model>] [--model <dir|org/repo|alias>] [--prompt-tokens N] [--gen-tokens N] [options]\n"
        "  mometal verify    [<model>] [--model <dir|org/repo|alias>] --tokens 1,2,3 [--top 10]\n"
        "  mometal eval-ppl  [<model>] [--model <dir|org/repo|alias>] --tokens-file <path> [--prefix-len 256] [--save-ref <file> | --eval-ref <file>]\n"
        "  mometal build-ane [<model>] [--model <dir|org/repo|alias>] [--out <dir>] [--format auto|hf4|lut4|nf4] [--ane-rows N] [options]\n"
        "                    (Qwen4: --format auto|f16|i8, the input-projection packs; auto = f16)\n"
        "  mometal --version | --help\n\n"
        "Model specs:\n"
        "  Local directory, HuggingFace repo ID cached locally (org/repo), or alias (qwen4, qwen3.8).\n\n"
        "Options:\n"
        "  -m, --model SPEC       Model directory, cached HuggingFace org/repo, or alias (also accepted positionally)\n"
        "  --max-tokens N         Max tokens to generate (default: 256)\n"
        "  --max-seq N            KV cache capacity for full-attention layers (default: 8192; Qwen4: 1048576 / Inkling2: RAM-adaptive up to 1048576, growable)\n"
        "  --kv-bits N            Full-attention KV cache precision: 16|8|4 (default: 8)\n"
        "  --sparse-kv-budget N   Optional Quest query-aware block-sparse decode budget (0 = exact dense, e.g. 8192 or 12288)\n"
        "  --temp T               Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k K              Top-k cutoff (default: 20)\n"
        "  --top-p P              Nucleus top-p (default: 0.95)\n"
        "  --presence-penalty P   Presence penalty (default: 0.0)\n"
        "  --seed N               RNG seed for stochastic sampling (default: 42)\n"
        "  --effort LEVEL         Reasoning effort: none|minimal|low|medium|high|xhigh (default: none)\n"
        "  --system TEXT          System prompt\n"
        "  --image PATH|DATA_URI  Attach an image to `mometal run` (repeatable, requires vision model)\n"
        "  --raw                  Skip chat template, tokenize prompt directly\n"
        "  --synthetic            Use uniform random token IDs as the bench prompt\n"
        "  --mtp MODE             MTP speculative decoding: auto|off|<path> (default: auto)\n"
        "  --mtp-depth N          Number of speculative draft tokens per round (default: auto [5 Qwen3.8, 1 Qwen4, 3 Inkling])\n"
        "  --dflash [DIR]         DFlash 2 speculative drafter: auto|off|<dir> (default: auto; falls back to MTP)\n"
        "  --no-dflash            Disable DFlash 2 speculative drafter (use built-in MTP)\n"
        "  --loop [DIR]           Qwen4 recurrent-depth loop adapter: auto|off|<dir> (default: off)\n"
        "  --no-loop              Disable Qwen4 recurrent-depth loop adapter\n"
        "  --loop-depth N         Qwen4 loop passes T (default: adapter default, e.g. 3; 1 disables looping)\n"
        "  --loop-cd-omega F      Qwen4 LoopCD-Hidden extrapolation weight (default: adapter default, e.g. 0.15)\n"
        "  --loop-cd-ref MODE     Qwen4 LoopCD reference pass: first|prev (default: adapter default)\n"
        "  --edit PATH            Qwen4 runtime rank-r output projection (e.g. edit.safetensors, exact FP32)\n"
        "  --edit-scale F         Override runtime edit projection strength s (default: value in safetensors)\n"
        "  --no-pld               Disable suffix-cache & Wide-DAG prompt-lookup speculative drafting\n"
        "  --suffix-dir DIR       Index source/text directory into suffix cache for speculative drafting (repeatable)\n"
        "  --ane-models DIR       ANE MLP directory: auto|off|<dir> (default: auto; falls back to GPU-only)\n"
        "  --ane-tag TAG          ANE model tag (e.g. hf4, lut4, nf4; default: auto per chip gen)\n"
        "  --ane-rows N           ANE MLP batch rows per dispatch: multiple of 16 in 96..512 (default: 256)\n"
        "  --ane-layout MODE      ANE MLP tensor layout: conv4d|linear2d (default: conv4d for build-ane; alias: --ane-conv4d / --ane-linear2d)\n"
        "  --ane-share            Enable single-copy ANE-Share (default: on; auto-builds .mlmodelc natively in C++ if missing)\n"
        "  --no-ane-share         Disable single-copy ANE-Share and use SIP-safe CoreML ANE prefill (auto-enabled on >=36GB Macs when SIP is on; use --ane-models off for pure GPU)\n"
        "                         Qwen4: prefill runs its input projections on the ANE from a separate FP16 copy (--ane-tag i8: int8),\n"
        "                         on by default when RAM allows; --ane-share and --no-ane-share both select it, --ane-models off turns it off\n"
        "  --cache-dir DIR        Enable disk-backed prefix/state cache in DIR\n"
        "  --max-disk-cache-gb N  Disk prefix cache size cap in GiB (default: 6; 0 = unlimited)\n"
        "  --min-cache-tokens N   Minimum prompt/turn tokens before saving a .micache checkpoint to SSD (default: 1024)\n"
        "  --model-name ID        Model ID reported by HTTP server (default: basename of --model)\n"
        "  --cors-origin ORIGIN   Extra web origin allowed to call the server, or '*' for any (default: pages on this machine only)\n"
        "  --api-key KEY          Require 'Authorization: Bearer KEY' or 'x-api-key: KEY' on every request (default: $MOMETAL_API_KEY, else none)\n"
        "  --no-keep-warm         Disable periodic idle GPU/ANE keep-warm pings in serve mode\n"
        "  --no-nvfp4-act         Inkling: skip NVFP4 activation rounding (faster, slight diff)\n"
    );
}

inline bool is_eos_token(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

inline int parse_strict_int(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid integer for " + flag + ": empty");
    size_t pos = 0;
    int v = std::stoi(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
    return v;
}

inline uint64_t parse_strict_u64(const std::string& s, const std::string& flag) {
    if (s.empty() || s[0] == '-') throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    size_t pos = 0;
    unsigned long long v = std::stoull(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    return static_cast<uint64_t>(v);
}

inline float parse_strict_float(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid float for " + flag + ": empty");
    size_t pos = 0;
    float v = std::stof(s, &pos);
    if (pos != s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid float for " + flag + ": " + s);
    return v;
}

inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(parse_strict_int(item.substr(a, b - a), "--tokens"));
    }
    return out;
}

struct CliOptions {
    std::string cmd;
    std::string model_dir;
    std::string prompt;
    std::string system_prompt;
    std::string effort = "none";
    std::string host = "127.0.0.1";
    std::string tokens_csv;
    std::string tokens_file;
    std::string save_ref_path;
    std::string eval_ref_path;
    std::string mtp_dir = "auto";
    std::string dflash_dir = "auto";
    bool mtp_explicit = false;
    bool dflash_explicit = false;
    LoopAdapterOptions loop_opt;
    EditAdapterOptions edit_opt;
    std::string ane_models_dir = "auto";
    std::string ane_tag = "auto";
    std::string ane_out_dir;
    std::string ane_format = "auto";
    std::string ane_layers_spec = "all";
    float ane_alpha = 0.85f;
    int ane_rows = 256;
    bool ane_rows_explicit = false;
    bool ane_conv4d = true;
    bool ane_conv4d_explicit = false;
    int ane_workers = 0; // 0 = auto: hardware_concurrency clamped to 4..12, at most 4 for large layers
    bool ane_mse_clip = true;
    std::string cache_dir;
    std::string model_name;
    std::string cors_origin;
    std::string api_key;
    bool enable_keep_warm = true;
    int max_disk_cache_gb = 6;
    int min_disk_cache_tokens = 1024;
    std::vector<std::string> suffix_dirs;
    std::vector<std::string> image_paths;
    int mtp_depth = 0; // 0 = auto per arch (5 Qwen3.8, 1 Qwen4, 3 Inkling)
    int port = 8089;
    int max_tokens = 256;
    int max_seq = 8192;
    bool max_seq_explicit = false;
    bool show_help = false;
    int kv_bits = 8;
    bool kv_bits_explicit = false;
    int ane_share_layers = 64;
    bool ane_share_explicit = false;
    int sparse_kv_budget = 0;
    int prompt_tokens_bench = 128;
    bool prompt_tokens_bench_explicit = false;
    bool bench_synthetic = false;
    int gen_tokens_bench = 64;
    int top_verify = 10;
    int eval_prefix_len = 256;
    bool raw_prompt = false;
    bool exact_nvfp4_act = true;
    bool enable_pld = true;
    SamplerConfig sc{0.0f, 20, 0.95f, 0.0f, 1.0f, 42};
    // Byte cap of the disk prefix cache, from --max-disk-cache-gb.
    uint64_t cache_max_bytes = 0;


    bool parse_args(int argc, char** argv);
};

inline bool CliOptions::parse_args(int argc, char** argv) {
    if (cmd != "run" && cmd != "chat" && cmd != "bench" && cmd != "verify" &&
        cmd != "eval-ppl" && cmd != "serve" && cmd != "build-ane") {
        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return false;
    }

    try {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "-h" || a == "--help") {
                show_help = true;
                print_usage();
                return true;
            }
            else if (a == "--model" || a == "-m") model_dir = next();
            else if (a == "--prompt" || a == "-p") prompt = next();
            else if (a == "--system") system_prompt = next();
            else if (a == "--max-tokens" || a == "-n") max_tokens = parse_strict_int(next(), a);
            else if (a == "--max-seq") { max_seq = parse_strict_int(next(), a); max_seq_explicit = true; }
            else if (a == "--kv-bits") { kv_bits = parse_strict_int(next(), a); kv_bits_explicit = true; }
            else if (a == "--temp") sc.temperature = parse_strict_float(next(), a);
            else if (a == "--top-k") sc.top_k = parse_strict_int(next(), a);
            else if (a == "--top-p") sc.top_p = parse_strict_float(next(), a);
            else if (a == "--presence-penalty") sc.presence_penalty = parse_strict_float(next(), a);
            else if (a == "--seed") sc.seed = parse_strict_u64(next(), a);
            else if (a == "--effort") effort = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = parse_strict_int(next(), a);
            else if (a == "--tokens") tokens_csv = next();
            else if (a == "--tokens-file") tokens_file = next();
            else if (a == "--prefix-len") eval_prefix_len = parse_strict_int(next(), a);
            else if (a == "--save-ref") save_ref_path = next();
            else if (a == "--eval-ref") eval_ref_path = next();
            else if (a == "--top") top_verify = parse_strict_int(next(), a);
            else if (a == "--prompt-tokens") { prompt_tokens_bench = parse_strict_int(next(), a); prompt_tokens_bench_explicit = true; }
            else if (a == "--gen-tokens") gen_tokens_bench = parse_strict_int(next(), a);
            else if (a == "--synthetic") bench_synthetic = true;
            else if (a == "--mtp") { mtp_dir = next(); mtp_explicit = true; }
            else if (a == "--mtp-depth") mtp_depth = parse_strict_int(next(), a);
            else if (a == "--dflash") {
                if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                    dflash_dir = argv[++i];
                } else {
                    dflash_dir = "auto";
                }
                dflash_explicit = true;
            }
            else if (a == "--no-dflash") { dflash_dir = "off"; dflash_explicit = true; }
            else if (a == "--loop") {
                if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                    loop_opt.dir = argv[++i];
                } else {
                    loop_opt.dir = "auto";
                }
            }
            else if (a == "--no-loop") { loop_opt.dir = "off"; }
            else if (a == "--loop-depth") { loop_opt.depth = parse_strict_int(next(), a); }
            else if (a == "--loop-cd-omega") { loop_opt.cd_omega = parse_strict_float(next(), a); }
            else if (a == "--loop-cd-ref") { loop_opt.cd_ref = next(); }
            else if (a == "--edit") { edit_opt.path = next(); }
            else if (a == "--edit-scale") { edit_opt.scale = parse_strict_float(next(), a); }
            else if (a == "--no-pld") enable_pld = false;
            else if (a == "--ane-models") ane_models_dir = next();
            else if (a == "--ane-tag") ane_tag = next();
            else if (a == "--ane-rows") { ane_rows = parse_strict_int(next(), a); ane_rows_explicit = true; }
            else if (a == "--ane-layout") {
                std::string lay = next();
                if (lay == "conv4d" || lay == "4d") { ane_conv4d = true; ane_conv4d_explicit = true; }
                else if (lay == "linear2d" || lay == "2d") { ane_conv4d = false; ane_conv4d_explicit = true; }
                else throw std::runtime_error("Invalid --ane-layout (expected conv4d or linear2d): " + lay);
            }
            else if (a == "--ane-conv4d") { ane_conv4d = true; ane_conv4d_explicit = true; }
            else if (a == "--ane-linear2d") { ane_conv4d = false; ane_conv4d_explicit = true; }
            else if (a == "--out") ane_out_dir = next();
            else if (a == "--format") ane_format = next();
            else if (a == "--layers") ane_layers_spec = next();
            else if (a == "--workers") ane_workers = parse_strict_int(next(), a);
            else if (a == "--alpha") ane_alpha = parse_strict_float(next(), a);
            else if (a == "--no-mse-clip") ane_mse_clip = false;
            else if (a == "--ane-share") { ane_share_layers = 64; ane_share_explicit = true; }
            else if (a == "--no-ane-share") { ane_share_layers = 0; ane_share_explicit = true; }
            else if (a == "--sparse-kv-budget") sparse_kv_budget = parse_strict_int(next(), a);
            else if (a == "--cache-dir") cache_dir = next();
            else if (a == "--max-disk-cache-gb") max_disk_cache_gb = parse_strict_int(next(), a);
            else if (a == "--min-cache-tokens") min_disk_cache_tokens = parse_strict_int(next(), a);
            else if (a == "--model-name") model_name = next();
            else if (a == "--cors-origin") cors_origin = next();
            else if (a == "--api-key") api_key = next();
            else if (a == "--no-keep-warm") enable_keep_warm = false;
            else if (a == "--suffix-dir") suffix_dirs.push_back(next());
            else if (a == "--image" || a == "-i") image_paths.push_back(next());
            else if (a == "--raw") raw_prompt = true;
            else if (a == "--no-nvfp4-act") exact_nvfp4_act = false;
            else if (model_dir.empty() && !a.empty() && a[0] != '-') {
                model_dir = a;
            }
            else {
                std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
                return false;
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Argument error: %s\n", ex.what());
        return false;
    }

    if (mtp_explicit && !dflash_explicit && mtp_dir != "off" && mtp_dir != "none") {
        dflash_dir = "off";
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: model path, HuggingFace repo ID, or alias is required (e.g. `mometal serve qwen4` or `--model <dir>`).\n");
        return false;
    }
    try {
        model_dir = resolve_model_spec(model_dir, /*require_config=*/true);
        if (dflash_dir != "auto" && dflash_dir != "off" && dflash_dir != "none" && !dflash_dir.empty()) {
            dflash_dir = resolve_model_spec(dflash_dir, /*require_config=*/true);
        }
        if (loop_opt.dir != "auto" && loop_opt.dir != "off" && loop_opt.dir != "none" && !loop_opt.dir.empty()) {
            loop_opt.dir = resolve_model_spec(loop_opt.dir, /*require_config=*/false);
        }
        if (!edit_opt.path.empty()) edit_opt.path = expand_tilde(edit_opt.path);
        if (!cache_dir.empty()) cache_dir = expand_tilde(cache_dir);
        if (!mtp_dir.empty() && mtp_dir != "auto" && mtp_dir != "off" && mtp_dir != "none") {
            mtp_dir = expand_tilde(mtp_dir);
        }
        if (!ane_models_dir.empty() && ane_models_dir != "auto" && ane_models_dir != "off" && ane_models_dir != "none") {
            ane_models_dir = expand_tilde(ane_models_dir);
        }
        if (!ane_out_dir.empty()) ane_out_dir = expand_tilde(ane_out_dir);
        if (!tokens_file.empty()) tokens_file = expand_tilde(tokens_file);
        if (!save_ref_path.empty()) save_ref_path = expand_tilde(save_ref_path);
        if (!eval_ref_path.empty()) eval_ref_path = expand_tilde(eval_ref_path);
        for (auto& sd : suffix_dirs) sd = expand_tilde(sd);
        for (auto& ip : image_paths) {
            if (ip.rfind("data:", 0) != 0 && ip.rfind("file://", 0) != 0) ip = expand_tilde(ip);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return false;
    }
    if (max_seq <= 0) {
        std::fprintf(stderr, "Error: --max-seq must be > 0 (got %d).\n", max_seq);
        return false;
    }
    if (max_tokens < 0) {
        std::fprintf(stderr, "Error: --max-tokens must be >= 0 (got %d).\n", max_tokens);
        return false;
    }
    if (sc.temperature < 0.0f) {
        std::fprintf(stderr, "Error: --temp must be >= 0 (got %g).\n", sc.temperature);
        return false;
    }
    if (sc.top_k < 0) {
        std::fprintf(stderr, "Error: --top-k must be >= 0 (got %d).\n", sc.top_k);
        return false;
    }
    if (sc.top_p <= 0.0f || sc.top_p > 1.0f) {
        std::fprintf(stderr, "Error: --top-p must be in (0, 1] (got %g).\n", sc.top_p);
        return false;
    }
    if (mtp_depth < 0) {
        std::fprintf(stderr, "Error: --mtp-depth must be >= 0 (got %d).\n", mtp_depth);
        return false;
    }
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4) {
        std::fprintf(stderr, "Error: --kv-bits must be 16, 8, or 4 (got %d).\n", kv_bits);
        return false;
    }
    if (port < 1 || port > 65535) {
        std::fprintf(stderr, "Error: --port must be in 1..65535 (got %d).\n", port);
        return false;
    }
    if (top_verify <= 0) {
        std::fprintf(stderr, "Error: --top must be > 0 (got %d).\n", top_verify);
        return false;
    }
    if (prompt_tokens_bench <= 0 || gen_tokens_bench <= 0) {
        std::fprintf(stderr, "Error: --prompt-tokens and --gen-tokens must be > 0.\n");
        return false;
    }
    if (eval_prefix_len <= 0) {
        std::fprintf(stderr, "Error: --prefix-len must be > 0 (got %d).\n", eval_prefix_len);
        return false;
    }
    if (ane_workers < 0) {
        std::fprintf(stderr, "Error: --workers must be >= 0 (got %d).\n", ane_workers);
        return false;
    }
    if (ane_rows < 96 || (ane_rows % 16) != 0 || ane_rows > 512) {
        std::fprintf(stderr, "Error: --ane-rows must be a multiple of 16 in 96..512 (got %d). Packs below 96 rows are no longer supported; the default is 256.\n", ane_rows);
        return false;
    }
    if (sparse_kv_budget < 0) {
        std::fprintf(stderr, "Error: --sparse-kv-budget must be >= 0 (got %d).\n", sparse_kv_budget);
        return false;
    }
    if (max_disk_cache_gb < 0) {
        std::fprintf(stderr, "Error: --max-disk-cache-gb must be >= 0 (got %d).\n", max_disk_cache_gb);
        return false;
    }
    if (min_disk_cache_tokens < 0) {
        std::fprintf(stderr, "Error: --min-cache-tokens must be >= 0 (got %d).\n", min_disk_cache_tokens);
        return false;
    }
    if (cors_origin.find('\r') != std::string::npos || cors_origin.find('\n') != std::string::npos) {
        std::fprintf(stderr, "Error: --cors-origin must not contain CR or LF characters.\n");
        return false;
    }
    if (api_key.empty()) {
        if (const char* env_key = std::getenv("MOMETAL_API_KEY")) api_key = env_key;
    }
    if (cmd == "serve" && api_key.empty() && host != "127.0.0.1" && host != "localhost" && host != "::1" && host != "[::1]") {
        std::fprintf(stderr, "[mometal] Warning: listening on %s without --api-key; any machine that can reach this "
                             "address can use the model.\n", host.c_str());
    }
    // Lowercase and validate --effort: chat_templates.cpp compares the value exactly, so "NONE" would not match.
    for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (effort == "off") effort = "none";
    if (effort != "none" && effort != "minimal" && effort != "low" &&
        effort != "medium" && effort != "high" && effort != "xhigh" && effort != "max") {
        std::fprintf(stderr, "Error: invalid --effort \"%s\" (expected none|minimal|low|medium|high|xhigh|max).\n",
                     effort.c_str());
        return false;
    }
    cache_max_bytes = static_cast<uint64_t>(max_disk_cache_gb) * 1024ull * 1024ull * 1024ull;
    return true;
}

} // namespace mi
