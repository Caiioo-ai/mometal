#import <Foundation/Foundation.h>

#include "runtime.hpp"
#include "ane_builder.hpp"
#include "inkling2.hpp"
#include "json.hpp"
#include "lfm3.hpp"
#include "metal_ctx.hpp"
#include "quant_spec.hpp"
#include "qwen38.hpp"
#include "qwen4.hpp"
#include "safetensors.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <vector>

extern "C" {
void* objc_autoreleasePoolPush(void);
void  objc_autoreleasePoolPop(void* pool);
}

namespace mi {

ScopedAutoreleasePool::ScopedAutoreleasePool() noexcept
    : pool_(objc_autoreleasePoolPush()) {}

ScopedAutoreleasePool::~ScopedAutoreleasePool() noexcept {
    if (pool_) {
        objc_autoreleasePoolPop(pool_);
        pool_ = nullptr;
    }
}

struct RuntimeContext::Impl {
    MetalContext ctx;
};

RuntimeContext::RuntimeContext() : impl_(std::make_unique<Impl>()) {}
RuntimeContext::~RuntimeContext() = default;

GpuDeviceSummary RuntimeContext::gpu_summary() const {
    GpuDeviceSummary s;
    s.device_name = impl_->ctx.device_name();
    s.gpu_tier = static_cast<int>(impl_->ctx.gpu_tier());
    s.estimated_gpu_cores = impl_->ctx.estimated_gpu_cores();
    s.estimated_bandwidth_gbs = impl_->ctx.estimated_bandwidth_gbs();
    s.recommended_max_working_set_size = impl_->ctx.recommended_max_working_set_size();
    return s;
}

std::unique_ptr<Model> RuntimeContext::load_model(const ModelLoadConfig& cfg) {
    MetalContext& ctx = impl_->ctx;
    const std::string& dir = cfg.model_dir;
    Json jcfg = parse_json(read_file_to_string(dir + "/config.json"));
    const std::string mtype = jcfg["model_type"].as_string();

    if (mtype == "qwen3_5" || mtype == "qwen3_5_text") {
        const int q_depth = (cfg.mtp_depth > 0) ? cfg.mtp_depth : 5;
        return std::make_unique<Qwen38Model>(
            ctx, dir, cfg.max_seq_len, cfg.mtp_path, q_depth, cfg.enable_pld,
            cfg.ane_dir, cfg.ane_tag, cfg.kv_bits, cfg.ane_share_layers,
            cfg.sparse_kv_budget, cfg.dflash_dir, cfg.ane_rows,
            cfg.ane_conv4d, cfg.ane_share_explicit);
    }

    if (mtype == "qwen4_moe" || mtype == "qwen4_moe_text") {
        std::vector<std::string> ignored;
        if (cfg.sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: Qwen4 does not support these options and ignores them:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, " (native QSA sparse attention)\n");
        }
        const int q4_kv_bits = cfg.kv_bits_explicit ? cfg.kv_bits : 8;
        Qwen4AneConfig acfg;
#ifdef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
        const bool models_off = true;
#else
        bool models_off = (cfg.ane_dir == "off" || cfg.ane_dir == "none");
        if (!models_off) {
            try {
                const QuantConfigMap qcfg = QuantConfigMap::from_config_file(dir + "/config.json");
                if (qcfg.loaded() && (!qcfg.default_spec().is_q4_g64() || qcfg.num_overrides() > 0u)) {
                    models_off = true;
                    std::fprintf(stderr,
                                 "[mometal] Qwen4 dynamic/mixed-bit quantization active: running prefill on GPU-only\n");
                }
            } catch (...) {
            }
        }
#endif
        if (cfg.ane_share_explicit && cfg.ane_share_layers > 0) {
            std::fprintf(stderr,
                         "[mometal] Note: Qwen4 has no single-copy --ane-share; it uses the separate-copy CoreML path "
                         "(its own copy of the input projections, works with SIP on)%s\n",
                         models_off ? ", which --ane-models off turns off" : "");
        }
        if (!models_off) {
            const int q4_ane_rows = cfg.ane_rows_explicit ? cfg.ane_rows : 256;
            AneLinearBuildOptions lo;
            lo.model_dir = dir;
            lo.format = (cfg.ane_tag == "auto" || cfg.ane_tag.empty()) ? "f16" : cfg.ane_tag;
            lo.rows = q4_ane_rows;
            lo.packs = qwen4_ane_linear_packs(dir);
            const bool auto_dir = (cfg.ane_dir == "auto");
            bool want = !auto_dir || cfg.ane_share_explicit;
            if (!want) {
                uint64_t weights = qwen4_wired_weight_bytes(dir), ram = 0;
                size_t len = sizeof(ram);
                if (sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) != 0) ram = 0;
                if (weights == 0) {
                    std::error_code ec;
                    for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
                        if (ec) break;
                        std::error_code fec;
                        if (f.path().extension() == ".safetensors" && f.is_regular_file(fec) && !fec) {
                            const auto sz = f.file_size(fec);
                            if (!fec) weights += sz;
                        }
                    }
                }
                const uint64_t packs = qwen4_ane_linear_pack_bytes(dir, lo.format);
                want = ram > 0 && weights + packs + (4ull << 30) <= ram / 100 * 85;
                if (!want) {
                    std::fprintf(stderr,
                                 "[mometal] Qwen4 prefill on the GPU only: wired weights (%.1f GB) and ANE packs (%.1f GB) "
                                 "leave too little of %.0f GB RAM (pass --no-ane-share to use the ANE anyway)\n",
                                 weights / 1e9, packs / 1e9, ram / 1e9);
                }
            }
            if (want) {
                const std::string pdir = auto_dir ? default_ane_linear_dir(dir, lo.format, q4_ane_rows) : cfg.ane_dir;
                std::string why;
                bool ok = verify_ane_linear_packs(lo, pdir, &why);
                if (!ok && auto_dir) {
                    lo.out_dir = pdir;
                    const AneBuildResult br = build_ane_linear_packs(lo);
                    ok = br.ok;
                    if (!ok) why = br.error;
                }
                if (ok) {
                    acfg.dir = pdir;
                    acfg.format = lo.format;
                    acfg.verified = true;
                } else {
                    std::fprintf(stderr,
                                 "[mometal] Warning: Qwen4 ANE packs in %s are not usable (%s); prefill runs on the GPU only\n",
                                 pdir.c_str(), why.c_str());
                }
            }
        }

        q4m::LoopOptions q4_loop{};
        q4_loop.dir = !cfg.loop_opt.dir.empty() ? cfg.loop_opt.dir : cfg.loop_dir;
        q4_loop.depth = cfg.loop_opt.depth;
        q4_loop.cd_omega = cfg.loop_opt.cd_omega;
        q4_loop.cd_ref = cfg.loop_opt.cd_ref;

        q4m::EditOptions q4_edit{};
        q4_edit.path = !cfg.edit_opt.path.empty() ? cfg.edit_opt.path : cfg.edit_path;
        q4_edit.scale = !std::isnan(cfg.edit_opt.scale) ? cfg.edit_opt.scale : cfg.edit_scale;

        return std::make_unique<Qwen4Model>(
            ctx, dir, cfg.max_seq_explicit ? cfg.max_seq_len : Qwen4Model::kDefaultMaxContext,
            acfg, cfg.mtp_path, cfg.mtp_depth, cfg.enable_pld, q4_kv_bits,
            cfg.dflash_dir, q4_loop, q4_edit);
    }

    if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") {
        std::vector<std::string> ignored;
        if (cfg.kv_bits_explicit && cfg.kv_bits != 16) ignored.push_back("--kv-bits");
        if (cfg.dflash_explicit && !cfg.dflash_dir.empty() && cfg.dflash_dir != "off" && cfg.dflash_dir != "none") {
            ignored.push_back("--dflash");
        }
        if (cfg.ane_share_explicit && cfg.ane_share_layers > 0) ignored.push_back("--ane-share");
        if (cfg.ane_dir != "auto" && cfg.ane_dir != "off" && cfg.ane_dir != "none") ignored.push_back("--ane-models");
        if (cfg.sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: Inkling2 ignores Qwen-only options:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, "\n");
        }
        const int i_depth = (cfg.mtp_depth > 0) ? cfg.mtp_depth : 3;
        const int i_max_seq = cfg.max_seq_explicit ? cfg.max_seq_len : Inkling2Model::kDefaultMaxContext;
        return std::make_unique<Inkling2Model>(ctx, dir, i_max_seq, cfg.exact_nvfp4_act, cfg.mtp_path, i_depth);
    }

    if (mtype == "lfm3" || mtype == "lfm3_text") {
        std::vector<std::string> ignored;
        if (cfg.dflash_explicit && !cfg.dflash_dir.empty() && cfg.dflash_dir != "off" && cfg.dflash_dir != "none") {
            ignored.push_back("--dflash");
        }
        if (!cfg.mtp_path.empty() && cfg.mtp_path != "auto" && cfg.mtp_path != "off" && cfg.mtp_path != "none") {
            ignored.push_back("--mtp");
        }
        if (cfg.ane_share_explicit && cfg.ane_share_layers > 0) ignored.push_back("--ane-share");
        if (cfg.ane_dir != "auto" && cfg.ane_dir != "off" && cfg.ane_dir != "none") ignored.push_back("--ane-models");
        if (cfg.sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: LFM3 ignores Qwen-only options:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, "\n");
        }
        const int lfm3_max_seq = cfg.max_seq_explicit ? cfg.max_seq_len : Lfm3Model::kDefaultMaxContext;
        const int lfm3_kv_bits = cfg.kv_bits_explicit ? cfg.kv_bits : 16;
        return std::make_unique<Lfm3Model>(ctx, dir, lfm3_max_seq, lfm3_kv_bits);
    }

    throw std::runtime_error("Unsupported model_type in config.json: " + mtype);
}

std::string read_text_file(const std::string& path) {
    return read_file_to_string(path);
}

std::vector<AneLinearPack> discover_qwen4_ane_linear_packs(const std::string& model_dir) {
    return qwen4_ane_linear_packs(model_dir);
}

} // namespace mi
