#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling2.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "json.hpp"
#include "memory_governor.hpp"
#include "prefix_cache.hpp"
#include "spec_runner.hpp"
#include "state_bank.hpp"
#include "state_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace mi {

namespace {

struct InkEmbedParams { uint32_t M, D; float eps; uint32_t V; };
struct AttnResParams {
    uint32_t M, D, n_closed, use_partial, n_q, closed_stride;
    float eps, scale;
};
struct CtrlParams { uint32_t M, D, R; float eps; uint32_t align_a, align_b; };
struct SconvParams { uint32_t M, C, H, has_add; float inv_div; uint32_t save_tape; };
struct InkAttnParams {
    uint32_t M, Hq, Hkv, D, d_rel, rel_extent, window, pos, kv_len, kv_cap;
    float qk_clip, rel_clip, log_alpha, log_floor, eps, scale;
    uint32_t num_splits;
};
struct RouterParams { uint32_t M, D, E, K; float route_scale; };
struct ActQuantParams { uint32_t rows, width; };
struct MoeNvfp4Params { uint32_t M, D, I, K_top; float gate_cap, up_cap; uint32_t use_act_quant; };
struct MoeGroupParams { uint32_t total_slots, E; };
struct SoftcapParams { uint32_t N; float cap; };
struct InkArgmaxParams { uint32_t M, N, K; float softcap; uint32_t align_ctrl; };
struct MtpMixParams { uint32_t M_out, D, row_offset; float eps, b0, b1, b2, b3; };
struct MtpAttnParams {
    uint32_t M, Hq, Hkv, D, pos, ctx_len, kv_cap, window;
    float eps, rope_theta, scale;
};
struct MtpAddNormParams { uint32_t M, D, has_res, write_sum; float eps; };
struct MarkovPrepParams { uint32_t rank, D, step, prev_idx, V, block_size; };

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline uint64_t dyn_pso_key(uint32_t qscheme, bool a16) noexcept {
    return (static_cast<uint64_t>(qscheme) << 1u) | (a16 ? 1ull : 0ull);
}

inline void resolve_aligned4(const TensorView& tv, uint32_t row_bytes,
                             size_t& out_off, uint32_t& out_ctrl) noexcept {
    if (tv.valid() && tv.buffer != nil && (row_bytes & 3u) == 0u) {
        const size_t aligned_off = tv.offset & ~size_t(3u);
        const size_t shift = tv.offset & size_t(3u);
        const size_t need_end = aligned_off + ((shift + tv.nbytes + 3u) & ~size_t(3u));
        if (static_cast<size_t>([(id<MTLBuffer>)tv.buffer length]) >= need_end) {
            out_off  = aligned_off;
            out_ctrl = 4u | static_cast<uint32_t>(shift);
            return;
        }
    }
    out_off  = tv.offset;
    out_ctrl = 0u;
}

static constexpr uint32_t kFcInkQs   = 3u;
static constexpr uint32_t kFcInkA16  = 4u;
static constexpr uint32_t kFcInkWF32 = 5u;
static constexpr uint32_t kFcM4Q4A16 = 30u; // FC_Q4_ALIGNED16 in shaders/mometal_q4.h

void validate_tensor(const TensorView& tv, const std::string& name, DType expected_dtype,
                     size_t expected_elems, bool min_elems_only = false) {
    if (!tv.valid()) {
        throw std::runtime_error("Inkling2Model: invalid tensor " + name);
    }
    if (tv.dtype != expected_dtype) {
        throw std::runtime_error("Inkling2Model: unexpected dtype for " + name);
    }
    const size_t elem_sz = dtype_size(expected_dtype);
    const size_t need_bytes = expected_elems * elem_sz;
    if (min_elems_only ? (tv.nbytes < need_bytes) : (tv.nbytes != need_bytes)) {
        throw std::runtime_error("Inkling2Model: size mismatch for " + name +
                                 " (got " + std::to_string(tv.nbytes) + " bytes, expected " +
                                 (min_elems_only ? ">= " : "") + std::to_string(need_bytes) + ")");
    }
}

void validate_tensor_bytes(const TensorView& tv, const std::string& name,
                           DType dt1, DType dt2, size_t expected_bytes) {
    if (!tv.valid() || (tv.dtype != dt1 && tv.dtype != dt2) || tv.nbytes != expected_bytes) {
        throw std::runtime_error("Inkling2Model: invalid dtype/size for " + name +
                                 " (got " + std::to_string(tv.nbytes) + " bytes, expected " +
                                 std::to_string(expected_bytes) + ")");
    }
}

} // namespace

Inkling2Model::LinearWeight Inkling2Model::LinearWeight::slice_rows(uint32_t row_start, uint32_t num_rows) const {
    if (num_rows == 0u || static_cast<uint64_t>(row_start) + num_rows > out_dim) {
        throw std::runtime_error("Inkling2Model: slice_rows out of bounds");
    }
    LinearWeight out;
    out.qspec   = qspec;
    out.out_dim = num_rows;
    out.in_dim  = in_dim;

    const size_t w_rb = qspec.row_bytes(in_dim);
    out.w = w;
    out.w.offset += static_cast<size_t>(row_start) * w_rb;
    out.w.nbytes  = static_cast<size_t>(num_rows) * w_rb;
    if (out.w.host_ptr) out.w.host_ptr += static_cast<size_t>(row_start) * w_rb;
    if (!out.w.shape.empty()) out.w.shape[0] = static_cast<int64_t>(num_rows);

    if (qspec.is_unquantized()) {
        out.s = out.w;
        out.b = out.w;
    } else {
        const size_t s_rb = qspec.scale_row_bytes(in_dim);
        out.s = s;
        out.s.offset += static_cast<size_t>(row_start) * s_rb;
        out.s.nbytes  = static_cast<size_t>(num_rows) * s_rb;
        if (out.s.host_ptr) out.s.host_ptr += static_cast<size_t>(row_start) * s_rb;
        if (!out.s.shape.empty()) out.s.shape[0] = static_cast<int64_t>(num_rows);

        out.b = b;
        out.b.offset += static_cast<size_t>(row_start) * s_rb;
        out.b.nbytes  = static_cast<size_t>(num_rows) * s_rb;
        if (out.b.host_ptr) out.b.host_ptr += static_cast<size_t>(row_start) * s_rb;
        if (!out.b.shape.empty()) out.b.shape[0] = static_cast<int64_t>(num_rows);
    }
    return out;
}

Inkling2Model::LinearWeight Inkling2Model::load_linear_native(
    const std::string& full_key, const std::unordered_map<std::string, int>& quant_bits,
    uint32_t expected_out, uint32_t expected_in, bool min_out_only
) {
    LinearWeight lw;
    lw.w = store_.get(full_key);
    if (!lw.w.valid() || lw.w.shape.size() != 2 || lw.w.shape[0] <= 0 || lw.w.shape[1] <= 0) {
        throw std::runtime_error("Inkling2Model: expected non-empty 2D weight tensor for " + full_key);
    }
    auto it = quant_bits.find(full_key);
    if (it != quant_bits.end() && store_.has(full_key + ".mtplx_scales")) {
        lw.s = store_.get(full_key + ".mtplx_scales");
        lw.b = store_.get(full_key + ".mtplx_biases");
        if (lw.w.dtype != DType::U32 || lw.s.dtype != DType::BF16 || lw.b.dtype != DType::BF16) {
            throw std::runtime_error("Inkling2Model: invalid quantized weight/scale/bias dtype for " + full_key);
        }
        if (lw.s.shape.size() != 2 || lw.b.shape.size() != 2 ||
            lw.s.shape != lw.b.shape || lw.s.shape[0] != lw.w.shape[0]) {
            throw std::runtime_error("Inkling2Model: scale/bias shape mismatch for " + full_key);
        }
        lw.out_dim = static_cast<uint32_t>(lw.w.shape[0]);
        const int bits = it->second;
        if (bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) {
            throw std::runtime_error("Unsupported mtplx bit width " + std::to_string(bits) + " for " + full_key);
        }
        lw.qspec = QuantSpec{static_cast<uint8_t>(bits), 64u, 0u};
        const int64_t total_bits = lw.w.shape[1] * 32LL;
        if ((total_bits % bits) != 0) {
            throw std::runtime_error("Inkling2Model: packed word width mismatch for " + full_key);
        }
        lw.in_dim = static_cast<uint32_t>(total_bits / bits);
        if (lw.in_dim == 0u || (lw.in_dim % 64u) != 0u ||
            lw.s.shape[1] != static_cast<int64_t>(lw.in_dim / 64u)) {
            throw std::runtime_error("Inkling2Model: quantized group-64 dimension mismatch for " + full_key);
        }
    } else {
        if (lw.w.dtype == DType::BF16) {
            lw.qspec = QuantSpec::bf16();
        } else if (lw.w.dtype == DType::F16) {
            lw.qspec = QuantSpec::f16();
        } else {
            throw std::runtime_error("Inkling2Model: expected BF16/F16 dtype for unquantized weight " + full_key);
        }
        lw.s = lw.w;
        lw.b = lw.w;
        lw.out_dim = static_cast<uint32_t>(lw.w.shape[0]);
        lw.in_dim  = static_cast<uint32_t>(lw.w.shape[1]);
    }
    if (expected_out > 0u && (min_out_only ? (lw.out_dim < expected_out) : (lw.out_dim != expected_out))) {
        throw std::runtime_error("Inkling2Model: out_dim mismatch for " + full_key +
                                 " (got " + std::to_string(lw.out_dim) + ", expected " +
                                 (min_out_only ? ">= " : "") + std::to_string(expected_out) + ")");
    }
    if (expected_in > 0u && lw.in_dim != expected_in) {
        throw std::runtime_error("Inkling2Model: in_dim mismatch for " + full_key +
                                 " (got " + std::to_string(lw.in_dim) + ", expected " +
                                 std::to_string(expected_in) + ")");
    }
    return lw;
}

Inkling2Model::LinearWeight Inkling2Model::load_linear_omlx(
    const std::string& prefix, const QuantConfigMap& qcfg,
    uint32_t expected_out, uint32_t expected_in, bool min_out_only
) {
    if (store_.has(prefix + ".tq_words")) {
        throw std::runtime_error(
            "Inkling2Model: unsupported oMLX Flint/trellis tensor '" + prefix +
            ".tq_words'; use an affine/NVFP4 oQe checkpoint (e.g., oQ3e-mtp, oQ4e-mtp, or oQ6e-mtp)");
    }
    LinearWeight lw;
    lw.w = store_.get(prefix + ".weight");
    if (!lw.w.valid() || lw.w.shape.size() != 2 || lw.w.shape[0] <= 0 || lw.w.shape[1] <= 0) {
        throw std::runtime_error("Inkling2Model: expected non-empty 2D weight tensor for " + prefix + ".weight");
    }
    lw.out_dim = static_cast<uint32_t>(lw.w.shape[0]);
    if (store_.has(prefix + ".scales")) {
        lw.s = store_.get(prefix + ".scales");
        lw.b = store_.get(prefix + ".biases");
        if (lw.w.dtype != DType::U32 || lw.s.dtype != DType::BF16 || lw.b.dtype != DType::BF16) {
            throw std::runtime_error("Inkling2Model: invalid MLX affine dtypes for " + prefix);
        }
        if (lw.s.shape.size() != 2 || lw.b.shape.size() != 2 ||
            lw.s.shape != lw.b.shape || lw.s.shape[0] != lw.w.shape[0]) {
            throw std::runtime_error("Inkling2Model: MLX scale/bias shape mismatch for " + prefix);
        }
        lw.in_dim = qcfg.resolve_in_dim(prefix, lw.w.shape[1], lw.s.shape[1], expected_in, &lw.qspec);
        if (lw.in_dim == 0u || (lw.in_dim % 32u) != 0u || (lw.in_dim % lw.qspec.group_size) != 0u) {
            throw std::runtime_error("Inkling2Model: unsupported quantized in_dim " + std::to_string(lw.in_dim) + " for " + prefix);
        }
    } else {
        if (lw.w.dtype == DType::BF16) {
            lw.qspec = QuantSpec::bf16();
        } else if (lw.w.dtype == DType::F16) {
            lw.qspec = QuantSpec::f16();
        } else {
            throw std::runtime_error("Inkling2Model: expected BF16/F16 unquantized weight for " + prefix);
        }
        lw.s = lw.w;
        lw.b = lw.w;
        lw.in_dim = static_cast<uint32_t>(lw.w.shape[1]);
    }
    if (expected_out > 0u && (min_out_only ? (lw.out_dim < expected_out) : (lw.out_dim != expected_out))) {
        throw std::runtime_error("Inkling2Model: out_dim mismatch for " + prefix +
                                 " (got " + std::to_string(lw.out_dim) + ", expected " +
                                 (min_out_only ? ">= " : "") + std::to_string(expected_out) + ")");
    }
    if (expected_in > 0u && lw.in_dim != expected_in) {
        throw std::runtime_error("Inkling2Model: in_dim mismatch for " + prefix +
                                 " (got " + std::to_string(lw.in_dim) + ", expected " +
                                 std::to_string(expected_in) + ")");
    }
    return lw;
}

Inkling2Model::ExpertProj Inkling2Model::load_expert_omlx(
    const std::string& prefix, const QuantConfigMap& qcfg,
    uint32_t out_dim, uint32_t in_dim, const TensorView& denom_2688
) {
    if (store_.has(prefix + ".tq_words")) {
        throw std::runtime_error(
            "Inkling2Model: unsupported oMLX Flint/trellis expert tensor '" + prefix +
            ".tq_words'; use an affine/NVFP4 oQe checkpoint (e.g., oQ3e-mtp, oQ4e-mtp, or oQ6e-mtp)");
    }
    ExpertProj ep;
    const size_t E_sz = static_cast<size_t>(num_experts_);
    ep.w = store_.get(prefix + ".weight");
    if (!ep.w.valid() || ep.w.shape.size() != 3 ||
        ep.w.shape[0] != static_cast<int64_t>(E_sz) || ep.w.shape[1] != static_cast<int64_t>(out_dim)) {
        throw std::runtime_error("Inkling2Model: invalid 3D expert tensor shape for " + prefix + ".weight");
    }

    if (store_.has(prefix + ".global_scale")) {
        // oMLX NVFP4 format: raw FP4 nibbles packed identically to native NVFP4, E4M3FN U8 scales,
        // and global_scale[E] == native amax[E] with outer_scale_denominator == 2688.0f.
        ep.fmt = ExpertFmt::NVFP4;
        ep.s     = store_.get(prefix + ".scales");
        ep.amax  = store_.get(prefix + ".global_scale");
        ep.denom = denom_2688;
        validate_tensor_bytes(ep.w, prefix + ".weight", DType::U32, DType::U8,
                              E_sz * static_cast<size_t>(out_dim) * (static_cast<size_t>(in_dim) / 2ull));
        validate_tensor_bytes(ep.s, prefix + ".scales", DType::U8, DType::F8_E4M3,
                              E_sz * static_cast<size_t>(out_dim) * (static_cast<size_t>(in_dim) / 16ull));
        validate_tensor(ep.amax, prefix + ".global_scale", DType::F32, E_sz);
        return ep;
    }

    if (store_.has(prefix + ".scales") && store_.has(prefix + ".biases")) {
        // MLX affine dynamic quant (3/4/5/6/8-bit x g32/64/128)
        ep.fmt = ExpertFmt::MLX_AFFINE;
        ep.s   = store_.get(prefix + ".scales");
        ep.b   = store_.get(prefix + ".biases");
        if (ep.w.dtype != DType::U32 || ep.s.dtype != DType::BF16 || ep.b.dtype != DType::BF16) {
            throw std::runtime_error("Inkling2Model: invalid MLX affine expert dtypes for " + prefix);
        }
        if (ep.s.shape.size() != 3 || ep.b.shape.size() != 3 ||
            ep.s.shape != ep.b.shape || ep.s.shape[0] != ep.w.shape[0] || ep.s.shape[1] != ep.w.shape[1]) {
            throw std::runtime_error("Inkling2Model: MLX affine expert scale/bias shape mismatch for " + prefix);
        }
        const uint32_t got_in = qcfg.resolve_in_dim(prefix, ep.w.shape[2], ep.s.shape[2], in_dim, &ep.qspec);
        if (got_in != in_dim || (in_dim % 32u) != 0u || (in_dim % ep.qspec.group_size) != 0u) {
            throw std::runtime_error("Inkling2Model: expert in_dim/spec mismatch for " + prefix);
        }
        return ep;
    }

    if (ep.w.dtype == DType::BF16 || ep.w.dtype == DType::F16) {
        ep.fmt   = ExpertFmt::MLX_AFFINE;
        ep.qspec = (ep.w.dtype == DType::BF16) ? QuantSpec::bf16() : QuantSpec::f16();
        ep.s     = ep.w;
        ep.b     = ep.w;
        validate_tensor(ep.w, prefix + ".weight", ep.w.dtype, E_sz * static_cast<size_t>(out_dim) * in_dim);
        return ep;
    }

    throw std::runtime_error("Inkling2Model: unrecognized expert quantization format for " + prefix);
}

id Inkling2Model::get_dyn_pso(std::unordered_map<uint64_t, id>& cache, const char* fn, uint32_t qscheme, bool a16) {
    const uint64_t key = dyn_pso_key(qscheme, a16);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    id pso = ctx_.pipeline_u32_constants(
        "inkling2", fn, "",
        {{kFcInkQs, qscheme}},
        {{kFcInkA16, a16}},
        PipelineHints::q4_weights(/*tg_mult32=*/true));
    cache.emplace(key, pso);
    return pso;
}

id Inkling2Model::get_m4_lin_pso(uint32_t qscheme, bool a16) {
    const uint64_t key = dyn_pso_key(qscheme, a16);
    auto it = pso_m4_lin_dyn_cache_.find(key);
    if (it != pso_m4_lin_dyn_cache_.end()) return it->second;
    id pso = ctx_.pipeline_u32_constants(
        "m4_matmul", "qmm_dyn_tiled_f16x_m4", "",
        {{mi::fc::FC_QUANT_SCHEME, qscheme}},
        {{kFcM4Q4A16, a16}},
        PipelineHints::q4_weights(/*tg_mult32=*/true));
    pso_m4_lin_dyn_cache_.emplace(key, pso);
    return pso;
}

id Inkling2Model::get_m4_moe_pso(std::unordered_map<uint64_t, id>& cache, const char* fn, uint32_t qscheme, bool a16) {
    const uint64_t key = dyn_pso_key(qscheme, a16);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    id pso = ctx_.pipeline_u32_constants(
        "m4_matmul", fn, "",
        {{mi::fc::FC_QUANT_SCHEME, qscheme}},
        {{mi::fc::FC_ALIGNED16, a16}},
        PipelineHints::q4_weights(/*tg_mult32=*/true));
    cache.emplace(key, pso);
    return pso;
}

Inkling2Model::Inkling2Model(
    MetalContext& ctx, const std::string& model_dir, int max_seq_len,
    bool exact_nvfp4_act, const std::string& mtp_dir, int mtp_depth
)
    : ctx_(ctx), max_seq_len_(max_seq_len), exact_nvfp4_act_(exact_nvfp4_act),
      mtp_depth_(std::clamp(mtp_depth, 1, 3)) {
    auto t0 = std::chrono::steady_clock::now();

    std::string shader_dir = MOMETAL_SHADER_DIR;
    ctx_.load_shader_file("common", shader_dir + "/common.metal");
    ctx_.load_shader_file("inkling2", shader_dir + "/inkling2.metal");

    pso_qmm_bf16_            = ctx_.pipeline("inkling2", "inkling_qmm_bf16_f32");
    pso_qmm_bf16_b4_         = ctx_.pipeline("inkling2", "inkling_qmm_bf16_m8");
    pso_qmm_bf16_tiled_      = ctx_.pipeline("inkling2", "inkling_qmm_bf16_tiled");
    pso_qmm_f32w_            = ctx_.pipeline_u32_constants("inkling2", "inkling_qmm_bf16_f32", "f32w", {}, {{kFcInkWF32, true}});
    pso_qmm_f32w_b4_         = ctx_.pipeline_u32_constants("inkling2", "inkling_qmm_bf16_m8", "f32w", {}, {{kFcInkWF32, true}});
    pso_qmm_f32w_tiled_      = ctx_.pipeline_u32_constants("inkling2", "inkling_qmm_bf16_tiled", "f32w", {}, {{kFcInkWF32, true}});
    pso_f32_to_f16_          = ctx_.pipeline("inkling2", "inkling_f32_to_f16");
    pso_rmsnorm_             = ctx_.pipeline("inkling2", "inkling_rmsnorm_f32_bf16w");
    pso_swiglu_              = ctx_.pipeline_u32_constants("common", "swiglu_f32_unified", "f32", {}, {{3u, false}});
    pso_copy_                = ctx_.pipeline("common", "vec_copy_f32");
    pso_argmax1_             = ctx_.pipeline("common", "argmax_stage1");
    pso_argmax2_             = ctx_.pipeline("common", "argmax_stage2");

    // Probe M5 Metal 4.0 NAX support (matching LinearExec::probe_metal4_nax policy).
    {
        const char* f_m4 = std::getenv("MOMETAL_FORCE_METAL4");
        const char* d_m4 = std::getenv("MOMETAL_DISABLE_METAL4");
        const bool force_m4   = (f_m4 != nullptr && std::string(f_m4) == "1");
        const bool disable_m4 = (d_m4 != nullptr && std::string(d_m4) == "1");
        if (ctx_.supports_metal4() && !disable_m4 && (ctx_.supports_apple10() || force_m4)) {
            metal4_nax_active_ = ctx_.load_library_metal4("m4_matmul", shader_dir + "/m4_matmul.metal");
        }
    }

    mem_shedder_id_ = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
        const uint8_t v = static_cast<uint8_t>(lvl);
        uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
        while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
        return 0u;
    });

    pso_ink_embed_           = ctx_.pipeline("inkling2", "inkling_embed_bf16_norm");
    pso_ink_attn_res_        = ctx_.pipeline_u32_constants("inkling2", "inkling_attn_res_unified", "plain", {}, {{0u, false}});
    pso_ink_attn_res_norm1_  = ctx_.pipeline_u32_constants("inkling2", "inkling_attn_res_unified", "norm1", {}, {{0u, true}});
    pso_ink_ctrl_fused_      = ctx_.pipeline("inkling2", "inkling_controller_norm_fused");
    pso_ink_ctrl_prep_       = ctx_.pipeline("inkling2", "inkling_ctrl_prep");
    pso_ink_ctrl_down_small_ = ctx_.pipeline("inkling2", "inkling_ctrl_down_small");
    pso_ink_ctrl_up_small_   = ctx_.pipeline("inkling2", "inkling_ctrl_up_gate_small");
    pso_ink_ctrl_up_tiled_   = ctx_.pipeline("inkling2", "inkling_ctrl_up_gate_tiled");
    pso_ink_sconv_st_        = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_unified", "st", {}, {{1u, false}});
    pso_ink_sconv_dy_        = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_unified", "dy", {}, {{1u, true}});
    pso_ink_sconv_st_pf_     = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_prefill", "st", {}, {{1u, false}});
    pso_ink_sconv_dy_pf_     = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_prefill", "dy", {}, {{1u, true}});
    pso_ink_q_rel_prep_      = ctx_.pipeline("inkling2", "inkling_q_rel_prep");
    pso_ink_kv_prep_         = ctx_.pipeline("inkling2", "inkling_kv_prep_write");
    pso_ink_rel_prof_        = ctx_.pipeline("inkling2", "inkling_rel_profiles");
    pso_ink_rel_prof_m1_     = ctx_.pipeline("inkling2", "inkling_rel_profiles_m1");
    pso_ink_rel_prof_tiled_  = ctx_.pipeline("inkling2", "inkling_rel_profiles_tiled");
    pso_ink_attn_            = ctx_.pipeline("inkling2", "inkling_rel_sink_attn_gated");
    pso_ink_attn_splitk_     = ctx_.pipeline("inkling2", "inkling_rel_sink_attn_splitk");
    pso_ink_attn_combine_    = ctx_.pipeline("inkling2", "inkling_rel_sink_attn_combine");
    pso_ink_flash_attn_      = ctx_.pipeline("inkling2", "inkling_rel_sink_flash_attn");
    pso_ink_router_gemv_bf16_ = ctx_.pipeline_u32_constants("inkling2", "inkling_router_gemv", "bf16w", {}, {{kFcInkWF32, false}});
    pso_ink_router_gemv_f32_  = ctx_.pipeline_u32_constants("inkling2", "inkling_router_gemv", "f32w", {}, {{kFcInkWF32, true}});
    pso_ink_router_sel_      = ctx_.pipeline("inkling2", "inkling_router_topk_select");
    pso_ink_act_q_           = ctx_.pipeline_u32_constants("inkling2", "inkling_quant_act_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_mxfp8_act_q_     = ctx_.pipeline_u32_constants("inkling2", "inkling_quant_act_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_w13_         = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_swiglu_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_w2_          = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_combine_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_mxfp8_w13_   = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_swiglu_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_mxfp8_w2_    = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_combine_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_sort_        = ctx_.pipeline("inkling2", "inkling_moe_group_sort");
    pso_ink_moe_sort_items_  = ctx_.pipeline("inkling2", "inkling_moe_group_sort_items");
    pso_ink_moe_w13_grp_     = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_grouped_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_w2_grp_      = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_grouped_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_mxfp8_w13_grp_ = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_grouped_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_mxfp8_w2_grp_  = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_grouped_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_reduce_      = ctx_.pipeline("inkling2", "inkling_moe_reduce_slots");
    pso_ink_moe_reduce_v4_   = ctx_.pipeline("inkling2", "inkling_moe_reduce_slots_v4");
    pso_ink_moe_reduce_f16_  = ctx_.pipeline("inkling2", "inkling_moe_reduce_slots_f16");
    pso_ink_softcap_         = ctx_.pipeline("inkling2", "inkling_logit_softcap");

    pso_mtp_mix_norm_        = ctx_.pipeline("inkling2", "inkling_mtp_mix_norm");
    pso_mtp_k_rope_          = ctx_.pipeline("inkling2", "inkling_mtp_k_rope_write");
    pso_mtp_qkv_prep_        = ctx_.pipeline("inkling2", "inkling_mtp_qkv_rope_prep");
    pso_mtp_attn_            = ctx_.pipeline("inkling2", "inkling_mtp_attn");
    pso_mtp_attn_splitk_     = ctx_.pipeline("inkling2", "inkling_mtp_attn_splitk");
    pso_mtp_attn_combine_    = ctx_.pipeline("inkling2", "inkling_mtp_attn_combine");
    pso_mtp_add_norm_        = ctx_.pipeline("inkling2", "inkling_mtp_add_norm");
    pso_mtp_fill_masks_      = ctx_.pipeline("inkling2", "inkling_mtp_fill_masks");
    pso_mtp_markov_prep_     = ctx_.pipeline("inkling2", "inkling_mtp_markov_prep");
    pso_mtp_markov_gate_     = ctx_.pipeline("inkling2", "inkling_mtp_markov_gate");
    pso_mtp_add_h_bias_      = ctx_.pipeline("inkling2", "inkling_mtp_add_h_bias");

    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = cfg["text_config"];

    hidden_size_         = static_cast<int>(tc["hidden_size"].as_int(2304));
    num_layers_          = static_cast<int>(tc["num_hidden_layers"].as_int(24));
    vocab_size_          = static_cast<int>(tc["vocab_size"].as_int(201024));
    unpadded_vocab_size_ = static_cast<int>(tc["unpadded_vocab_size"].as_int(200058));
    num_heads_           = static_cast<int>(tc["num_attention_heads"].as_int(24));
    num_kv_heads_        = static_cast<int>(tc["num_key_value_heads"].as_int(8));
    head_dim_            = static_cast<int>(tc["head_dim"].as_int(128));
    d_rel_               = static_cast<int>(tc["d_rel"].as_int(16));
    rel_extent_          = static_cast<int>(tc["rel_extent"].as_int(1024));
    sliding_window_      = static_cast<int>(tc["sliding_window_size"].as_int(1024));
    attn_res_block_      = static_cast<int>(tc["n_layers_per_attn_res_block"].as_int(6));
    num_experts_         = static_cast<int>(tc["n_routed_experts"].as_int(128));
    top_k_               = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
    moe_inter_           = static_cast<int>(tc["intermediate_size"].as_int(1152));
    route_scale_         = static_cast<float>(tc["route_scale"].as_double(8.0));
    gate_softcap_        = static_cast<float>(tc["mlp_gate_softcap"].as_double(4.0));
    up_softcap_          = static_cast<float>(tc["mlp_up_softcap"].as_double(25.0));
    logit_softcap_       = static_cast<float>(tc["final_logit_softcapping"].as_double(30.0));
    qk_clip_             = static_cast<float>(tc["qk_l2_clip_threshold"].as_double(22.627416997969522));
    rel_clip_            = static_cast<float>(tc["rel_l2_clip_threshold"].as_double(8.0));
    log_alpha_           = static_cast<float>(tc["log_scaling_alpha"].as_double(0.1));
    log_floor_           = static_cast<float>(tc["log_scaling_n_floor"].as_double(8192.0));
    rms_eps_             = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    model_max_length_    = static_cast<int>(std::max<int64_t>(8192, tc["model_max_length"].as_int(1048576)));

    const Json& lc = tc["loop_config"];
    core_start_ = static_cast<int>(lc["core_start"].as_int(6));
    core_end_   = static_cast<int>(lc["core_end"].as_int(18));
    num_passes_ = static_cast<int>(lc["num_passes"].as_int(3));
    gate_rank_  = static_cast<int>(lc["gate_rank"].as_int(64));

    // Check the hyperparameters against the fixed threadgroup and scratch buffer sizes of the kernels.
    if (hidden_size_ <= 0 || hidden_size_ > 2304 || (hidden_size_ % 32) != 0) {
        throw std::runtime_error("Inkling2Model: unsupported hidden_size " + std::to_string(hidden_size_) +
                                 " (expected multiple of 32 in 1..2304)");
    }
    if (num_layers_ <= 0) {
        throw std::runtime_error("Inkling2Model: num_hidden_layers must be > 0");
    }
    if (vocab_size_ <= 0 || unpadded_vocab_size_ <= 0 || unpadded_vocab_size_ > vocab_size_) {
        throw std::runtime_error("Inkling2Model: invalid vocab_size / unpadded_vocab_size");
    }
    if (num_heads_ <= 0 || num_kv_heads_ <= 0 || (num_heads_ % num_kv_heads_) != 0) {
        throw std::runtime_error("Inkling2Model: invalid attention head counts");
    }
    if (head_dim_ != 128) {
        throw std::runtime_error("Inkling2Model: unsupported head_dim " + std::to_string(head_dim_) + " (expected 128)");
    }
    if (d_rel_ != 16) {
        throw std::runtime_error("Inkling2Model: unsupported d_rel " + std::to_string(d_rel_) + " (expected 16)");
    }
    if (rel_extent_ <= 0 || sliding_window_ <= 0) {
        throw std::runtime_error("Inkling2Model: rel_extent and sliding_window_size must be > 0");
    }
    if (attn_res_block_ <= 0) {
        throw std::runtime_error("Inkling2Model: n_layers_per_attn_res_block must be > 0");
    }
    if (num_experts_ <= 0 || num_experts_ > 128) {
        throw std::runtime_error("Inkling2Model: n_routed_experts out of supported range 1..128");
    }
    if (top_k_ <= 0 || top_k_ > 8 || top_k_ > num_experts_) {
        throw std::runtime_error("Inkling2Model: num_experts_per_tok out of supported range 1..8");
    }
    if (moe_inter_ <= 0 || (moe_inter_ % 32) != 0) {
        throw std::runtime_error("Inkling2Model: intermediate_size must be a positive multiple of 32 (got " +
                                 std::to_string(moe_inter_) + ")");
    }
    if (core_start_ < 0 || core_end_ < core_start_ || core_end_ > num_layers_ || num_passes_ < 1) {
        throw std::runtime_error("Inkling2Model: invalid loop_config core_start/core_end/num_passes");
    }
    if (gate_rank_ <= 0 || gate_rank_ > 64 || (gate_rank_ % 4) != 0) {
        throw std::runtime_error("Inkling2Model: gate_rank must be a multiple of 4 in 1..64 (got " +
                                 std::to_string(gate_rank_) + ")");
    }
    {
        int entry_bnd = 0, core_bnd = 0, post_bnd = 0;
        for (int i = 0; i < core_start_; ++i) if ((i % attn_res_block_) == 0) ++entry_bnd;
        for (int i = core_start_; i < core_end_; ++i) if ((i % attn_res_block_) == 0) ++core_bnd;
        for (int i = core_end_; i < num_layers_; ++i) if ((i % attn_res_block_) == 0) ++post_bnd;
        if (entry_bnd > 4 || (entry_bnd + core_bnd + post_bnd) > 6 || std::max(1, core_bnd) > 4) {
            throw std::runtime_error("Inkling2Model: AttnRes boundary count exceeds scratch buffer capacity");
        }
    }

    std::set<int> local_ids;
    for (const auto& lid : tc["local_layer_ids"].as_array()) {
        local_ids.insert(static_cast<int>(lid.as_int()));
    }

    // Optional per-tensor quantization from MLX `quantization` (oMLX oQe) or `mtplx_inkling_precision`.
    // QuantConfigMap::from_json throws cleanly on unsupported Flint/trellis (`omlx_oqh`) checkpoints.
    const QuantConfigMap qcfg = QuantConfigMap::from_json(cfg);
    std::unordered_map<std::string, int> quant_bits;
    if (cfg.contains("mtplx_inkling_precision") && cfg["mtplx_inkling_precision"].is_object()) {
        for (const auto& [k, v] : cfg["mtplx_inkling_precision"].as_object()) {
            quant_bits[k] = static_cast<int>(v["bits"].as_int(8));
        }
    }

    // Map the weights zero-copy in place, skipping both native (`model.visual.`) and oMLX (`vision_tower.`) vision towers.
    // All inkling2.metal kernels (BF16, F16, F32, NVFP4, MXFP8, and 3/4/5/6/8-bit dynamic affine) use byte-safe
    // packed_uchar* loads when unaligned, so no aligned copy buffer is ever needed.
    store_.load_dir(ctx_.device(), model_dir, {"model.visual.", "vision_tower."},
                    /*prefetch_now=*/true, /*allow_unaligned_q4=*/true,
                    /*allow_unaligned_bf16=*/true);

    const bool is_omlx = store_.has("model.embed.weight");
    const uint32_t D_u      = static_cast<uint32_t>(hidden_size_);
    const uint32_t q_dim_u  = static_cast<uint32_t>(num_heads_ * head_dim_);
    const uint32_t kv_dim_u = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    const uint32_t r_dim_u  = static_cast<uint32_t>(num_heads_ * d_rel_);
    const size_t   D_sz_v   = static_cast<size_t>(hidden_size_);
    const size_t   E_sz     = static_cast<size_t>(num_experts_);
    const size_t   I_sz     = static_cast<size_t>(moe_inter_);
    const int      core_size = core_end_ - core_start_;

    std::vector<QuantSpec> loaded_specs;
    bool has_nvfp4_experts = false;
    bool has_mxfp8_experts = false;
    bool has_affine_experts = false;

    auto record_linear_spec = [&](const LinearWeight& w) {
        loaded_specs.push_back(w.qspec);
    };

    if (is_omlx) {
        const float denom_val = 2688.0f;
        buf_nvfp4_denom_2688_ = ctx_.alloc_shared_copy(&denom_val, sizeof(float));
        TensorView denom_2688;
        denom_2688.buffer = buf_nvfp4_denom_2688_;
        denom_2688.offset = 0;
        denom_2688.nbytes = sizeof(float);
        denom_2688.dtype  = DType::F32;
        denom_2688.shape  = {1};

        embed_        = load_linear_omlx("model.embed", qcfg, static_cast<uint32_t>(vocab_size_), D_u, /*min_out_only=*/true);
        embed_norm_   = store_.get("model.embed_norm.weight");
        final_norm_   = store_.get("model.norm.weight");
        output_query_ = store_.get("model.final_input.query");
        unembed_      = load_linear_omlx("lm_head", qcfg, static_cast<uint32_t>(unpadded_vocab_size_), D_u, /*min_out_only=*/true);
        record_linear_spec(embed_);
        record_linear_spec(unembed_);
        validate_tensor(embed_norm_,   "model.embed_norm.weight", DType::BF16, D_sz_v);
        validate_tensor(final_norm_,   "model.norm.weight",       DType::BF16, D_sz_v);
        validate_tensor(output_query_, "model.final_input.query", DType::F32,  D_sz_v);

        if (core_size > 0) {
            msg_queries_buf_.resize(core_size);
            for (int i = 0; i < core_size; ++i) {
                const std::string mq_key = "model.layers." + std::to_string(core_start_ + i) + ".loop_message.query";
                const TensorView& mq = store_.get(mq_key);
                validate_tensor(mq, mq_key, DType::F32, 4ull * D_sz_v);
                if (!mq.host_ptr) {
                    throw std::runtime_error("Inkling2Model: missing host_ptr for " + mq_key);
                }
                msg_queries_buf_[i] = ctx_.alloc_shared_copy(mq.host_ptr, 4ull * D_sz_v * sizeof(float));
            }
        }

        layers_.resize(num_layers_);
        for (int i = 0; i < num_layers_; ++i) {
            const std::string lp = "model.layers." + std::to_string(i) + ".";
            LayerWeights& lw = layers_[i];
            lw.is_sliding  = (local_ids.count(i) > 0);
            lw.is_boundary = (i % attn_res_block_) == 0;
            if (i > 0) {
                lw.attn_query = store_.get(lp + "attn_input.query");
                validate_tensor(lw.attn_query, lp + "attn_input.query",
                                DType::F32, (lw.is_sliding ? 1ull : 3ull) * D_sz_v);
            }
            lw.mlp_query = store_.get(lp + "mlp_input.query");
            validate_tensor(lw.mlp_query, lp + "mlp_input.query", DType::F32, D_sz_v);

            if (lw.is_sliding) {
                lw.attn_norm = store_.get(lp + "attn_norm.weight");
                validate_tensor(lw.attn_norm, lp + "attn_norm.weight", DType::BF16, D_sz_v);
            } else {
                lw.q_input_norm = store_.get(lp + "q_input_norm.weight");
                lw.k_input_norm = store_.get(lp + "k_input_norm.weight");
                lw.v_input_norm = store_.get(lp + "v_input_norm.weight");
                validate_tensor(lw.q_input_norm, lp + "q_input_norm.weight", DType::BF16, D_sz_v);
                validate_tensor(lw.k_input_norm, lp + "k_input_norm.weight", DType::BF16, D_sz_v);
                validate_tensor(lw.v_input_norm, lp + "v_input_norm.weight", DType::BF16, D_sz_v);
            }
            lw.mlp_norm = store_.get(lp + "mlp_norm.weight");
            validate_tensor(lw.mlp_norm, lp + "mlp_norm.weight", DType::BF16, D_sz_v);

            if (lw.is_sliding) {
                const uint32_t expected_in_proj = q_dim_u + 2u * kv_dim_u + r_dim_u + q_dim_u + static_cast<uint32_t>(num_heads_);
                LinearWeight in_proj = load_linear_omlx(lp + "attn.in_proj", qcfg, expected_in_proj, D_u);
                record_linear_spec(in_proj);
                uint32_t off = 0u;
                lw.wq_du     = in_proj.slice_rows(off, q_dim_u);  off += q_dim_u;
                lw.wk_dv     = in_proj.slice_rows(off, kv_dim_u); off += kv_dim_u;
                lw.wv_dv     = in_proj.slice_rows(off, kv_dim_u); off += kv_dim_u;
                const uint32_t rgs_start = off;
                lw.wr_du     = in_proj.slice_rows(off, r_dim_u);  off += r_dim_u;
                lw.gate_attn = in_proj.slice_rows(off, q_dim_u);  off += q_dim_u;
                lw.sink_proj = in_proj.slice_rows(off, static_cast<uint32_t>(num_heads_));
                lw.in_proj_all = in_proj;
                lw.w_rgs       = in_proj.slice_rows(rgs_start, r_dim_u + q_dim_u + static_cast<uint32_t>(num_heads_));
                lw.has_fused_in_proj = true;
            } else {
                const uint32_t expected_q_proj = q_dim_u + r_dim_u + q_dim_u + static_cast<uint32_t>(num_heads_);
                const uint32_t dyn_dim_u       = 4u * static_cast<uint32_t>(num_kv_heads_);
                LinearWeight qp = load_linear_omlx(lp + "attn.q_proj", qcfg, expected_q_proj, D_u);
                LinearWeight kp = load_linear_omlx(lp + "attn.k_proj", qcfg, kv_dim_u + dyn_dim_u, D_u);
                LinearWeight vp = load_linear_omlx(lp + "attn.v_proj", qcfg, kv_dim_u + dyn_dim_u, D_u);
                record_linear_spec(qp);
                record_linear_spec(kp);
                record_linear_spec(vp);
                uint32_t qoff = 0u;
                lw.wq_du            = qp.slice_rows(qoff, q_dim_u); qoff += q_dim_u;
                lw.wr_du            = qp.slice_rows(qoff, r_dim_u); qoff += r_dim_u;
                lw.gate_attn        = qp.slice_rows(qoff, q_dim_u); qoff += q_dim_u;
                lw.sink_proj        = qp.slice_rows(qoff, static_cast<uint32_t>(num_heads_));
                lw.wk_dv            = kp.slice_rows(0u, kv_dim_u);
                lw.k_sconv_dyn_proj = kp.slice_rows(kv_dim_u, dyn_dim_u);
                lw.wv_dv            = vp.slice_rows(0u, kv_dim_u);
                lw.v_sconv_dyn_proj = vp.slice_rows(kv_dim_u, dyn_dim_u);
                lw.q_proj_all       = qp;
                lw.k_proj_all       = kp;
                lw.v_proj_all       = vp;
                lw.has_fused_in_proj = true;
            }
            lw.wo_ud = load_linear_omlx(lp + "attn.o_proj", qcfg, D_u, q_dim_u);
            record_linear_spec(lw.wo_ud);

            lw.q_scale   = store_.get(lp + "attn.q_scale");
            lw.r_scale   = store_.get(lp + "attn.r_scale");
            lw.rel_basis = store_.get(lp + "attn.rel_proj");
            validate_tensor(lw.q_scale,   lp + "attn.q_scale",  DType::BF16, static_cast<size_t>(q_dim_u));
            validate_tensor(lw.r_scale,   lp + "attn.r_scale",  DType::BF16, static_cast<size_t>(r_dim_u));
            validate_tensor(lw.rel_basis, lp + "attn.rel_proj", DType::BF16, static_cast<size_t>(d_rel_) * rel_extent_);

            if (lw.is_sliding) {
                lw.k_sconv_w = store_.get(lp + "attn.k_conv");
                lw.v_sconv_w = store_.get(lp + "attn.v_conv");
                validate_tensor(lw.k_sconv_w, lp + "attn.k_conv", DType::BF16, 4ull * kv_dim_u);
                validate_tensor(lw.v_sconv_w, lp + "attn.v_conv", DType::BF16, 4ull * kv_dim_u);
            } else {
                lw.k_sconv_w = store_.get(lp + "attn.k_static");
                lw.v_sconv_w = store_.get(lp + "attn.v_static");
                validate_tensor(lw.k_sconv_w, lp + "attn.k_static", DType::BF16, 4ull * kv_dim_u);
                validate_tensor(lw.v_sconv_w, lp + "attn.v_static", DType::BF16, 4ull * kv_dim_u);
            }
            lw.attn_sconv_w = store_.get(lp + "attn_conv");
            lw.mlp_sconv_w  = store_.get(lp + "mlp_conv");
            validate_tensor(lw.attn_sconv_w, lp + "attn_conv", DType::BF16, 4ull * D_sz_v);
            validate_tensor(lw.mlp_sconv_w,  lp + "mlp_conv",  DType::BF16, 4ull * D_sz_v);

            lw.router_w    = store_.get(lp + "mlp.router_weight");
            lw.router_bias = store_.get(lp + "mlp.router_bias");
            if (lw.router_w.dtype == DType::F32) {
                lw.router_w_f32 = true;
                validate_tensor(lw.router_w, lp + "mlp.router_weight", DType::F32, E_sz * D_sz_v);
            } else {
                lw.router_w_f32 = false;
                validate_tensor(lw.router_w, lp + "mlp.router_weight", DType::BF16, E_sz * D_sz_v);
            }
            validate_tensor(lw.router_bias, lp + "mlp.router_bias", DType::F32, E_sz);

            lw.w13 = load_expert_omlx(lp + "mlp.experts.w13", qcfg, 2u * static_cast<uint32_t>(moe_inter_), D_u, denom_2688);
            lw.w2  = load_expert_omlx(lp + "mlp.experts.w2",  qcfg, D_u, static_cast<uint32_t>(moe_inter_), denom_2688);
            for (const ExpertProj* ep : {&lw.w13, &lw.w2}) {
                if (ep->fmt == ExpertFmt::NVFP4) has_nvfp4_experts = true;
                else if (ep->fmt == ExpertFmt::MXFP8) has_mxfp8_experts = true;
                else {
                    has_affine_experts = true;
                    loaded_specs.push_back(ep->qspec);
                }
            }

            if (store_.has(lp + "loop_down")) {
                lw.has_controllers = true;
                const size_t R_sz = static_cast<size_t>(gate_rank_);
                const TensorView ld = store_.get(lp + "loop_down");
                const TensorView gf = store_.get(lp + "loop_gain_forget");
                validate_tensor(ld, lp + "loop_down",        DType::F32, 4ull * 2ull * D_sz_v * R_sz);
                validate_tensor(gf, lp + "loop_gain_forget", DType::F32, 4ull * R_sz * (2ull * D_sz_v));
                if (!ld.host_ptr || !gf.host_ptr) {
                    throw std::runtime_error("Inkling2Model: missing host_ptr for loop controllers at layer " + std::to_string(i));
                }
                const float* ld_p = reinterpret_cast<const float*>(ld.host_ptr);
                const float* gf_p = reinterpret_cast<const float*>(gf.host_ptr);
                const char* cnames[4] = {"attn", "k", "v", "mlp"};
                std::vector<uint16_t> down_bf(R_sz * 2ull * D_sz_v);
                std::vector<uint16_t> gain_bf(D_sz_v * R_sz);
                std::vector<uint16_t> forg_bf(D_sz_v * R_sz);
                for (int c = 0; c < 4; ++c) {
                    // loop_down[c, half, d, r] -> native down[r, half*D + d]
                    const float* ldc = ld_p + static_cast<size_t>(c) * 2ull * D_sz_v * R_sz;
                    for (size_t half = 0; half < 2u; ++half) {
                        const float* ldh = ldc + half * D_sz_v * R_sz;
                        for (size_t d = 0; d < D_sz_v; ++d) {
                            const float* ldd = ldh + d * R_sz;
                            for (size_t r = 0; r < R_sz; ++r) {
                                down_bf[r * (2ull * D_sz_v) + half * D_sz_v + d] = f32_to_bf16_rne(ldd[r]);
                            }
                        }
                    }
                    // loop_gain_forget[c, r, 0..D-1] -> gain[d, r], [c, r, D..2D-1] -> forget[d, r]
                    const float* gfc = gf_p + static_cast<size_t>(c) * R_sz * (2ull * D_sz_v);
                    for (size_t r = 0; r < R_sz; ++r) {
                        const float* gfr = gfc + r * (2ull * D_sz_v);
                        for (size_t d = 0; d < D_sz_v; ++d) {
                            gain_bf[d * R_sz + r] = f32_to_bf16_rne(gfr[d]);
                            forg_bf[d * R_sz + r] = f32_to_bf16_rne(gfr[D_sz_v + d]);
                        }
                    }
                    const std::string cp = lp + "controllers." + cnames[c] + ".";
                    lw.ctrl[c].down   = store_.add_owned_tensor(ctx_.device(), cp + "down_weight", DType::BF16,
                                                                {static_cast<int64_t>(R_sz), static_cast<int64_t>(2ull * D_sz_v)},
                                                                down_bf.data(), down_bf.size() * sizeof(uint16_t));
                    lw.ctrl[c].gain   = store_.add_owned_tensor(ctx_.device(), cp + "gain_weight", DType::BF16,
                                                                {static_cast<int64_t>(D_sz_v), static_cast<int64_t>(R_sz)},
                                                                gain_bf.data(), gain_bf.size() * sizeof(uint16_t));
                    lw.ctrl[c].forget = store_.add_owned_tensor(ctx_.device(), cp + "forget_weight", DType::BF16,
                                                                {static_cast<int64_t>(D_sz_v), static_cast<int64_t>(R_sz)},
                                                                forg_bf.data(), forg_bf.size() * sizeof(uint16_t));
                }
            }
        }
    } else {
        const std::string pfx = "model.llm.";
        embed_        = load_linear_native(pfx + "embed.weight", quant_bits,
                                           static_cast<uint32_t>(vocab_size_), D_u, /*min_out_only=*/true);
        embed_norm_   = store_.get(pfx + "embed_norm.weight");
        final_norm_   = store_.get(pfx + "norm.weight");
        output_query_ = store_.get(pfx + "attn_res.output_query");
        unembed_      = load_linear_native(pfx + "unembed.weight", quant_bits,
                                           static_cast<uint32_t>(unpadded_vocab_size_), D_u, /*min_out_only=*/true);
        record_linear_spec(embed_);
        record_linear_spec(unembed_);
        validate_tensor(embed_norm_,   pfx + "embed_norm.weight",    DType::BF16, D_sz_v);
        validate_tensor(final_norm_,   pfx + "norm.weight",          DType::BF16, D_sz_v);
        validate_tensor(output_query_, pfx + "attn_res.output_query", DType::F32, D_sz_v);

        // Assemble the cross-pass message queries [core_size, 4, D] from main [core_size*2, D] and kv [core_size*2, D].
        if (core_size > 0) {
            const TensorView& mq_main = store_.get(pfx + "middle_cycle_cross_pass_queries");
            const TensorView& mq_kv   = store_.get(pfx + "middle_cycle_cross_pass_kv_queries");
            const size_t need_mq_bytes = static_cast<size_t>(core_size) * 2ull * static_cast<size_t>(hidden_size_) * sizeof(float);
            if (mq_main.dtype != DType::F32 || mq_kv.dtype != DType::F32 ||
                !mq_main.host_ptr || !mq_kv.host_ptr ||
                mq_main.nbytes < need_mq_bytes || mq_kv.nbytes < need_mq_bytes) {
                throw std::runtime_error("Inkling2Model: invalid middle_cycle_cross_pass_queries tensor dtype/size");
            }
            const uint8_t* main_b = mq_main.host_ptr;
            const uint8_t* kv_b   = mq_kv.host_ptr;
            const size_t row_bytes = D_sz_v * sizeof(float);
            msg_queries_buf_.resize(core_size);
            for (int i = 0; i < core_size; ++i) {
                std::vector<float> q4(static_cast<size_t>(4) * hidden_size_);
                // [main[i,0], kv[i,0], kv[i,1], main[i,1]]
                std::memcpy(q4.data() + 0 * hidden_size_, main_b + static_cast<size_t>(2 * i + 0) * row_bytes, row_bytes);
                std::memcpy(q4.data() + 1 * hidden_size_, kv_b   + static_cast<size_t>(2 * i + 0) * row_bytes, row_bytes);
                std::memcpy(q4.data() + 2 * hidden_size_, kv_b   + static_cast<size_t>(2 * i + 1) * row_bytes, row_bytes);
                std::memcpy(q4.data() + 3 * hidden_size_, main_b + static_cast<size_t>(2 * i + 1) * row_bytes, row_bytes);
                msg_queries_buf_[i] = ctx_.alloc_shared_copy(q4.data(), q4.size() * sizeof(float));
            }
        }

        // Per-layer weights
        layers_.resize(num_layers_);
        for (int i = 0; i < num_layers_; ++i) {
            std::string lp = pfx + "layers." + std::to_string(i) + ".";
            LayerWeights& lw = layers_[i];
            lw.is_sliding  = (local_ids.count(i) > 0);
            lw.is_boundary = (i % attn_res_block_) == 0;
            if (i > 0) {
                lw.attn_query = store_.get(pfx + "attn_res.attn_queries." + std::to_string(i - 1));
                validate_tensor(lw.attn_query, pfx + "attn_res.attn_queries." + std::to_string(i - 1),
                                DType::F32, (lw.is_sliding ? 1ull : 3ull) * D_sz_v);
            }
            lw.mlp_query = store_.get(pfx + "attn_res.mlp_queries." + std::to_string(i));
            validate_tensor(lw.mlp_query, pfx + "attn_res.mlp_queries." + std::to_string(i), DType::F32, D_sz_v);

            if (lw.is_sliding) {
                lw.attn_norm = store_.get(lp + "attn_norm.weight");
                validate_tensor(lw.attn_norm, lp + "attn_norm.weight", DType::BF16, D_sz_v);
            } else {
                lw.q_input_norm = store_.get(lp + "q_input_norm.weight");
                lw.k_input_norm = store_.get(lp + "k_input_norm.weight");
                lw.v_input_norm = store_.get(lp + "v_input_norm.weight");
                validate_tensor(lw.q_input_norm, lp + "q_input_norm.weight", DType::BF16, D_sz_v);
                validate_tensor(lw.k_input_norm, lp + "k_input_norm.weight", DType::BF16, D_sz_v);
                validate_tensor(lw.v_input_norm, lp + "v_input_norm.weight", DType::BF16, D_sz_v);
            }
            lw.mlp_norm = store_.get(lp + "mlp_norm.weight");
            validate_tensor(lw.mlp_norm, lp + "mlp_norm.weight", DType::BF16, D_sz_v);

            lw.wq_du     = load_linear_native(lp + "attn.wq_du.weight",           quant_bits, q_dim_u,  D_u);
            lw.wk_dv     = load_linear_native(lp + "attn.wk_dv.weight",           quant_bits, kv_dim_u, D_u);
            lw.wv_dv     = load_linear_native(lp + "attn.wv_dv.weight",           quant_bits, kv_dim_u, D_u);
            lw.wr_du     = load_linear_native(lp + "attn.wr_du.weight",           quant_bits, r_dim_u,  D_u);
            lw.sink_proj = load_linear_native(lp + "attn.attn_sink_proj.weight",  quant_bits, static_cast<uint32_t>(num_heads_), D_u);
            lw.gate_attn = load_linear_native(lp + "attn.gate_attn.weight",       quant_bits, q_dim_u,  D_u);
            lw.wo_ud     = load_linear_native(lp + "attn.wo_ud.weight",           quant_bits, D_u,      q_dim_u);
            record_linear_spec(lw.wq_du);
            record_linear_spec(lw.wk_dv);
            record_linear_spec(lw.wv_dv);
            record_linear_spec(lw.wr_du);
            record_linear_spec(lw.sink_proj);
            record_linear_spec(lw.gate_attn);
            record_linear_spec(lw.wo_ud);

            lw.q_scale   = store_.get(lp + "attn.q_l2_clip.scale");
            lw.r_scale   = store_.get(lp + "attn.rel_l2_clip.scale");
            lw.rel_basis = store_.get(lp + "attn.rel_logits_proj.proj");
            validate_tensor(lw.q_scale,   lp + "attn.q_l2_clip.scale",      DType::BF16, static_cast<size_t>(q_dim_u));
            validate_tensor(lw.r_scale,   lp + "attn.rel_l2_clip.scale",    DType::BF16, static_cast<size_t>(r_dim_u));
            validate_tensor(lw.rel_basis, lp + "attn.rel_logits_proj.proj", DType::BF16, static_cast<size_t>(d_rel_) * rel_extent_);

            if (lw.is_sliding) {
                lw.k_sconv_w = store_.get(lp + "attn.k_sconv.weight");
                lw.v_sconv_w = store_.get(lp + "attn.v_sconv.weight");
                validate_tensor(lw.k_sconv_w, lp + "attn.k_sconv.weight", DType::BF16, 4ull * kv_dim_u);
                validate_tensor(lw.v_sconv_w, lp + "attn.v_sconv.weight", DType::BF16, 4ull * kv_dim_u);
            } else {
                lw.k_sconv_w = store_.get(lp + "attn.k_sconv.static_w");
                lw.v_sconv_w = store_.get(lp + "attn.v_sconv.static_w");
                validate_tensor(lw.k_sconv_w, lp + "attn.k_sconv.static_w", DType::BF16, 4ull * kv_dim_u);
                validate_tensor(lw.v_sconv_w, lp + "attn.v_sconv.static_w", DType::BF16, 4ull * kv_dim_u);
                lw.k_sconv_dyn_proj = load_linear_native(lp + "attn.k_sconv.weight_proj", quant_bits,
                                                         4u * static_cast<uint32_t>(num_kv_heads_), D_u);
                lw.v_sconv_dyn_proj = load_linear_native(lp + "attn.v_sconv.weight_proj", quant_bits,
                                                         4u * static_cast<uint32_t>(num_kv_heads_), D_u);
                record_linear_spec(lw.k_sconv_dyn_proj);
                record_linear_spec(lw.v_sconv_dyn_proj);
            }
            lw.attn_sconv_w = store_.get(lp + "attn_sconv.weight");
            lw.mlp_sconv_w  = store_.get(lp + "mlp_sconv.weight");
            validate_tensor(lw.attn_sconv_w, lp + "attn_sconv.weight", DType::BF16, 4ull * D_sz_v);
            validate_tensor(lw.mlp_sconv_w,  lp + "mlp_sconv.weight",  DType::BF16, 4ull * D_sz_v);

            lw.router_w     = store_.get(lp + "mlp.gate.weight");
            lw.router_bias  = store_.get(lp + "mlp.gate.bias");
            lw.router_w_f32 = (lw.router_w.dtype == DType::F32);
            validate_tensor(lw.router_w,    lp + "mlp.gate.weight", lw.router_w_f32 ? DType::F32 : DType::BF16, E_sz * D_sz_v);
            validate_tensor(lw.router_bias, lp + "mlp.gate.bias",   DType::F32,  E_sz);

            lw.w13.w     = store_.get(lp + "mlp.experts.w13_weight");
            lw.w13.s     = store_.get(lp + "mlp.experts.w13_weight_scale");
            lw.w2.w      = store_.get(lp + "mlp.experts.w2_weight");
            lw.w2.s      = store_.get(lp + "mlp.experts.w2_weight_scale");
            const bool is_mxfp8 = (lw.w13.w.dtype == DType::F8_E4M3);
            if (is_mxfp8) {
                lw.w13.fmt = ExpertFmt::MXFP8;
                lw.w2.fmt  = ExpertFmt::MXFP8;
                has_mxfp8_experts = true;
                validate_tensor(lw.w13.w, lp + "mlp.experts.w13_weight",       DType::F8_E4M3, E_sz * (2ull * I_sz) * D_sz_v);
                validate_tensor(lw.w13.s, lp + "mlp.experts.w13_weight_scale", DType::U8,      E_sz * (2ull * I_sz) * (D_sz_v / 32ull));
                validate_tensor(lw.w2.w,  lp + "mlp.experts.w2_weight",        DType::F8_E4M3, E_sz * D_sz_v * I_sz);
                validate_tensor(lw.w2.s,  lp + "mlp.experts.w2_weight_scale",  DType::U8,      E_sz * D_sz_v * (I_sz / 32ull));
            } else {
                lw.w13.fmt = ExpertFmt::NVFP4;
                lw.w2.fmt  = ExpertFmt::NVFP4;
                has_nvfp4_experts = true;
                validate_tensor(lw.w13.w, lp + "mlp.experts.w13_weight", DType::U8, E_sz * (2ull * I_sz) * (D_sz_v / 2ull));
                validate_tensor_bytes(lw.w13.s, lp + "mlp.experts.w13_weight_scale", DType::F8_E4M3, DType::U8,
                                      E_sz * (2ull * I_sz) * (D_sz_v / 16ull));
                validate_tensor(lw.w2.w, lp + "mlp.experts.w2_weight", DType::U8, E_sz * D_sz_v * (I_sz / 2ull));
                validate_tensor_bytes(lw.w2.s, lp + "mlp.experts.w2_weight_scale", DType::F8_E4M3, DType::U8,
                                      E_sz * D_sz_v * (I_sz / 16ull));
                lw.w13.amax  = store_.get(lp + "mlp.experts.w13_weight_amax");
                lw.w13.denom = store_.get(lp + "mlp.experts.w13_weight_outer_scale_denominator");
                lw.w2.amax   = store_.get(lp + "mlp.experts.w2_weight_amax");
                lw.w2.denom  = store_.get(lp + "mlp.experts.w2_weight_outer_scale_denominator");
                validate_tensor(lw.w13.amax,  lp + "mlp.experts.w13_weight_amax", DType::F32, E_sz);
                validate_tensor(lw.w13.denom, lp + "mlp.experts.w13_weight_outer_scale_denominator", DType::F32, 1ull);
                validate_tensor(lw.w2.amax,   lp + "mlp.experts.w2_weight_amax",  DType::F32, E_sz);
                validate_tensor(lw.w2.denom,  lp + "mlp.experts.w2_weight_outer_scale_denominator", DType::F32, 1ull);
            }

            if (store_.has(lp + "controllers.attn.down_weight")) {
                lw.has_controllers = true;
                const char* cnames[4] = {"attn", "k", "v", "mlp"};
                const size_t R_sz = static_cast<size_t>(gate_rank_);
                for (int c = 0; c < 4; ++c) {
                    std::string cp = lp + "controllers." + cnames[c] + ".";
                    lw.ctrl[c].down   = store_.get(cp + "down_weight");
                    lw.ctrl[c].forget = store_.get(cp + "forget_weight");
                    lw.ctrl[c].gain   = store_.get(cp + "gain_weight");
                    validate_tensor(lw.ctrl[c].down,   cp + "down_weight",   DType::BF16, R_sz * (2ull * D_sz_v));
                    validate_tensor(lw.ctrl[c].forget, cp + "forget_weight", DType::BF16, D_sz_v * R_sz);
                    validate_tensor(lw.ctrl[c].gain,   cp + "gain_weight",   DType::BF16, D_sz_v * R_sz);
                }
            }
        }
    }

    // Pre-warm only the dynamic-quant specialized PSOs actually required by this checkpoint.
    {
        auto warm_lin = [&](const LinearWeight& w) {
            const uint32_t qs = w.qspec.scheme_code();
            const bool a16    = w.is_aligned16();
            if (!w.qspec.is_bf16()) {
                (void)get_dyn_pso(pso_dyn_lin_f32_cache_, "inkling_qmm_dyn_f32", qs, a16);
                (void)get_dyn_pso(pso_dyn_lin_m8_fast_cache_, "inkling_qmm_dyn_m8_fast", qs, a16);
                (void)get_dyn_pso(pso_dyn_lin_tiled64_cache_, "inkling_qmm_dyn_tiled64", qs, a16);
                (void)get_dyn_pso(pso_dyn_lin_tiled64_f16x_cache_, "inkling_qmm_dyn_tiled64_f16x", qs, a16);
            }
            if (metal4_nax_active_ && (w.in_dim % 32u) == 0u) {
                (void)get_m4_lin_pso(qs, a16);
            }
        };
        if (!embed_.qspec.is_bf16()) {
            (void)get_dyn_pso(pso_dyn_embed_cache_, "inkling_embed_dyn_norm", embed_.qspec.scheme_code(), embed_.is_aligned16());
        }
        warm_lin(unembed_);
        if (!unembed_.qspec.is_bf16() && (unembed_.in_dim % 32u) == 0u) {
            (void)get_dyn_pso(pso_dyn_lin_argmax_cache_, "inkling_qmm_dyn_argmax",
                              unembed_.qspec.scheme_code(), unembed_.is_aligned16());
            (void)get_dyn_pso(pso_dyn_lin_m8_argmax_cache_, "inkling_qmm_dyn_m8_argmax",
                              unembed_.qspec.scheme_code(), unembed_.is_aligned16());
        }
        for (const auto& lw : layers_) {
            warm_lin(lw.wq_du);
            warm_lin(lw.wk_dv);
            warm_lin(lw.wv_dv);
            warm_lin(lw.wr_du);
            warm_lin(lw.sink_proj);
            warm_lin(lw.gate_attn);
            warm_lin(lw.wo_ud);
            if (lw.has_fused_in_proj) {
                if (lw.is_sliding) {
                    warm_lin(lw.in_proj_all);
                    warm_lin(lw.w_rgs);
                } else {
                    warm_lin(lw.q_proj_all);
                    warm_lin(lw.k_proj_all);
                    warm_lin(lw.v_proj_all);
                }
            }
            if (!lw.is_sliding) {
                warm_lin(lw.k_sconv_dyn_proj);
                warm_lin(lw.v_sconv_dyn_proj);
            }
            if (lw.w13.fmt == ExpertFmt::MLX_AFFINE) {
                const uint32_t qs = lw.w13.qspec.scheme_code();
                const bool a16 = lw.w13.is_aligned16(D_u);
                (void)get_dyn_pso(pso_dyn_moe_w13_cache_, "inkling_moe_w13_dyn", qs, a16);
                (void)get_dyn_pso(pso_dyn_moe_w13_grp_gemv_cache_, "inkling_moe_w13_dyn_grp_gemv", qs, a16);
                (void)get_dyn_pso(pso_dyn_moe_w13_grp128_cache_, "inkling_moe_w13_dyn_grp128_f16", qs, a16);
                if (metal4_nax_active_) (void)get_m4_moe_pso(pso_m4_moe_w13_wl_cache_, "m4_ink_moe_w13_dyn_wl", qs, a16);
            }
            if (lw.w2.fmt == ExpertFmt::MLX_AFFINE) {
                const uint32_t qs = lw.w2.qspec.scheme_code();
                const bool a16 = lw.w2.is_aligned16(static_cast<uint32_t>(moe_inter_));
                (void)get_dyn_pso(pso_dyn_moe_w2_cache_, "inkling_moe_w2_dyn", qs, a16);
                (void)get_dyn_pso(pso_dyn_moe_w2_slot_cache_, "inkling_moe_w2_dyn_slot", qs, a16);
                (void)get_dyn_pso(pso_dyn_moe_w2_grp_gemv_cache_, "inkling_moe_w2_dyn_grp_gemv", qs, a16);
                (void)get_dyn_pso(pso_dyn_moe_w2_grp128_cache_, "inkling_moe_w2_dyn_grp128_f16", qs, a16);
                if (metal4_nax_active_) (void)get_m4_moe_pso(pso_m4_moe_w2_wl_cache_, "m4_ink_moe_w2_dyn_wl", qs, a16);
            }
        }
    }
    if (num_passes_ > 1) {
        for (int i = core_start_; i < core_end_; ++i) {
            if (!layers_[i].has_controllers) {
                throw std::runtime_error("Inkling2Model: core layer " + std::to_string(i) +
                                         " missing required loop controller weights");
            }
        }
    }

    // Adaptive prefill chunk size: amortizes the 22.8 GB of MoE/attn weights across 512 tokens on >= 24 GiB Macs
    // Visit schedule. With the default config: [0..5, (6..17) x 3, 18..23], 48 visits.
    for (int i = 0; i < core_start_; ++i) visit_order_.push_back(i);
    for (int p = 0; p < num_passes_; ++p) {
        for (int i = core_start_; i < core_end_; ++i) visit_order_.push_back(i);
    }
    for (int i = core_end_; i < num_layers_; ++i) visit_order_.push_back(i);

    // Resolve optional MTP drafter path early so RAM-adaptive max_seq_len accounts for its weights and full-attention KV block.
    std::string resolved_mtp = mtp_dir;
    if (resolved_mtp == "off" || resolved_mtp == "none") {
        resolved_mtp.clear();
    } else if (resolved_mtp == "auto") {
        std::string cand = model_dir + "/mtp.safetensors";
        if (std::filesystem::exists(cand)) resolved_mtp = cand;
        else resolved_mtp.clear();
    }
    if (!resolved_mtp.empty() && std::filesystem::is_directory(resolved_mtp)) {
        resolved_mtp = resolved_mtp + "/mtp.safetensors";
    }

    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t ws_bytes = ctx_.recommended_max_working_set_size();
    const int target_chunk = (ws_bytes >= (24ull << 30)) ? 512 : ((ws_bytes >= (16ull << 30)) ? 256 : 128);
    const int sliding_ring_cap = ((sliding_window_ + std::max(target_chunk, 16) + 16 + 31) / 32) * 32;

    if (max_seq_len_ <= 0) {
        size_t n_full_kv = 0;
        size_t n_sliding_kv = 0;
        for (int lidx : visit_order_) {
            if (layers_[lidx].is_sliding) ++n_sliding_kv;
            else ++n_full_kv;
        }
        size_t mtp_file_bytes = 0;
        if (!resolved_mtp.empty() && std::filesystem::exists(resolved_mtp)) {
            std::error_code ec;
            mtp_file_bytes = static_cast<size_t>(std::filesystem::file_size(resolved_mtp, ec));
            if (ec) mtp_file_bytes = 0;
            n_full_kv += 1; // MTP layer 1 is full-attention
            n_sliding_kv += 2;
        }
        const size_t sliding_kv_bytes = n_sliding_kv * static_cast<size_t>(sliding_ring_cap) * 2ull * kv_dim * sizeof(uint16_t);
        const size_t fixed_bytes = store_.total_mapped_bytes() + mtp_file_bytes + sliding_kv_bytes + (512ull << 20);
        const size_t bytes_per_tok = std::max<size_t>(1, n_full_kv) * 2ull * kv_dim * sizeof(uint16_t);
        const size_t headroom = (ws_bytes > fixed_bytes) ? (ws_bytes - fixed_bytes) : 0;
        const size_t kv_budget = static_cast<size_t>(static_cast<double>(headroom) * 0.70);
        const int64_t raw_toks = static_cast<int64_t>(kv_budget / bytes_per_tok);
        const int64_t rounded = (raw_toks / 4096) * 4096;
        max_seq_len_ = static_cast<int>(std::clamp<int64_t>(rounded, 8192, model_max_length_));
    } else {
        max_seq_len_ = std::min(max_seq_len_, model_max_length_);
    }
    chunk_size_ = std::max(1, std::min(max_seq_len_, target_chunk));

    // Per-visit KV and short-conv caches.
    // Full-attention KV caches start compact (<= 4096 tokens) and grow dynamically on demand up to max_seq_len_.
    // The sliding ring needs at least window + chunk_size - 1 slots, so that a prefill of chunk_size tokens does not
    // overwrite KV slots that attention still reads. With 16 slots of MTP slack, rounded up to 32.
    const int eff_sliding_cap  = std::max(1, std::min(max_seq_len_, sliding_ring_cap));
    full_kv_cap_ = std::min(max_seq_len_, 4096);
    visit_states_.resize(visit_order_.size());
    size_t kv_bytes = 0;
    for (size_t v = 0; v < visit_order_.size(); ++v) {
        int lidx = visit_order_[v];
        VisitState& vs = visit_states_[v];
        vs.is_sliding = layers_[lidx].is_sliding;
        vs.kv_cap = vs.is_sliding ? eff_sliding_cap : full_kv_cap_;
        size_t kv_sz = static_cast<size_t>(vs.kv_cap) * kv_dim * sizeof(uint16_t);
        vs.k_cache = ctx_.alloc_private(kv_sz);
        vs.v_cache = ctx_.alloc_private(kv_sz);
        vs.conv_k    = ctx_.alloc_private(3ull * kv_dim * sizeof(float));
        vs.conv_v    = ctx_.alloc_private(3ull * kv_dim * sizeof(float));
        vs.conv_attn = ctx_.alloc_private(3ull * hidden_size_ * sizeof(float));
        vs.conv_mlp  = ctx_.alloc_private(3ull * hidden_size_ * sizeof(float));
        kv_bytes += 2 * kv_sz + 3ull * (2 * kv_dim + 2 * hidden_size_) * sizeof(float);
    }

    if (!resolved_mtp.empty()) {
        // The drafter tensors are all BF16 and only inkling2.metal kernels read them, at any byte offset.
        mtp_store_.load_file(ctx_.device(), resolved_mtp, /*prefetch_now=*/true, {},
                             /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);

        std::set<int> mtp_local = {0, 2};
        const Json* mc_ptr = nullptr;
        if (tc.contains("mtp_config") && tc["mtp_config"].is_object()) {
            mc_ptr = &tc["mtp_config"];
        } else if (cfg.contains("mtp_config") && cfg["mtp_config"].is_object()) {
            mc_ptr = &cfg["mtp_config"];
        }
        if (mc_ptr != nullptr) {
            const Json& mc = *mc_ptr;
            mtp_num_layers_  = static_cast<int>(mc["num_hidden_layers"].as_int(3));
            mtp_inter_       = static_cast<int>(mc["intermediate_size"].as_int(9216));
            mtp_block_size_  = static_cast<int>(mc["block_size"].as_int(8));
            mtp_markov_rank_ = static_cast<int>(mc["markov_rank"].as_int(256));
            mtp_rope_theta_  = static_cast<float>(mc["rope_theta"].as_double(1000000.0));
            if (mc.contains("local_layer_ids") && mc["local_layer_ids"].is_array()) {
                mtp_local.clear();
                for (const auto& lid : mc["local_layer_ids"].as_array()) mtp_local.insert(static_cast<int>(lid.as_int()));
            }
            if (mc.contains("target_layer_ids") && mc["target_layer_ids"].is_array()) {
                const auto& tids = mc["target_layer_ids"].as_array();
                for (size_t i = 0; i < std::min<size_t>(4, tids.size()); ++i) {
                    target_capture_ids_[i] = static_cast<int>(tids[i].as_int());
                }
            }
        }

        if (mtp_num_layers_ <= 0 || mtp_num_layers_ > 3) {
            throw std::runtime_error("Inkling2Model: mtp num_hidden_layers out of supported range 1..3");
        }
        if (mtp_block_size_ < 2 || mtp_block_size_ > 8) {
            throw std::runtime_error("Inkling2Model: mtp block_size out of supported range 2..8");
        }
        // Keep mtp_depth_ + 1 <= mtp_block_size_: Markov step s reads row s + 1 of buf_mtp_normed_.
        mtp_depth_ = std::min(mtp_depth_, mtp_block_size_ - 1);
        if (mtp_inter_ <= 0 || (mtp_inter_ % 32) != 0 || mtp_markov_rank_ <= 0) {
            throw std::runtime_error("Inkling2Model: mtp intermediate_size must be a positive multiple of 32 and markov_rank > 0");
        }
        for (int c = 0; c < 4; ++c) {
            if (target_capture_ids_[c] < 0 || target_capture_ids_[c] > static_cast<int>(visit_order_.size())) {
                throw std::runtime_error("Inkling2Model: mtp target_layer_ids[" + std::to_string(c) + "] out of visit range");
            }
        }

        // softmax(fuse_weight [4, 4], axis=-1), computed once on the CPU. memcpy because the tensor may be unaligned.
        TensorView fw = mtp_store_.get("fuse_weight");
        if (fw.dtype != DType::BF16 || !fw.host_ptr || fw.nbytes < 16u * sizeof(uint16_t)) {
            throw std::runtime_error("Inkling2Model: invalid MTP fuse_weight tensor dtype/size (expected BF16 [4, 4])");
        }
        for (int r = 0; r < 4; ++r) {
            float vals[4];
            float mx = -1e30f;
            for (int c = 0; c < 4; ++c) {
                uint16_t raw = 0;
                std::memcpy(&raw, fw.host_ptr + static_cast<size_t>(r * 4 + c) * sizeof(uint16_t), sizeof(uint16_t));
                vals[c] = bf16_bits_to_f32(raw);
                mx = std::max(mx, vals[c]);
            }
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) { vals[c] = std::exp(vals[c] - mx); sum += vals[c]; }
            for (int c = 0; c < 4; ++c) mtp_blend_[r][c] = vals[c] / sum;
        }

        const size_t mtp_R = static_cast<size_t>(mtp_markov_rank_);
        const size_t mtp_I = static_cast<size_t>(mtp_inter_);
        const size_t mtp_rnn_in = 2ull * mtp_R + 2ull * D_sz_v;

        mtp_mask_embed_         = mtp_store_.get("mask_embed");
        mtp_output_norm_        = mtp_store_.get("norm.weight");
        mtp_markov_dflare_norm_ = mtp_store_.get("markov_head.dflare_norm.weight");
        mtp_markov_w1_          = mtp_store_.get("markov_head.markov_w1.weight");
        mtp_markov_rnn_w_       = mtp_store_.get("markov_head.rnn_proj.weight");
        mtp_markov_rnn_b_       = mtp_store_.get("markov_head.rnn_proj.bias");
        mtp_markov_hid_w_       = mtp_store_.get("markov_head.hidden_out.weight");
        mtp_markov_hid_b_       = mtp_store_.get("markov_head.hidden_out.bias");

        validate_tensor(mtp_mask_embed_,         "mtp:mask_embed",                     DType::BF16, D_sz_v);
        validate_tensor(mtp_output_norm_,        "mtp:norm.weight",                    DType::BF16, D_sz_v);
        validate_tensor(mtp_markov_dflare_norm_, "mtp:markov_head.dflare_norm.weight", DType::BF16, D_sz_v);
        if (!mtp_markov_w1_.valid() || mtp_markov_w1_.dtype != DType::BF16 ||
            mtp_markov_w1_.shape.size() != 2 || mtp_markov_w1_.shape[0] <= 0 ||
            mtp_markov_w1_.shape[1] != static_cast<int64_t>(mtp_markov_rank_)) {
            throw std::runtime_error("Inkling2Model: invalid mtp markov_head.markov_w1.weight dtype/shape");
        }
        validate_tensor(mtp_markov_rnn_w_, "mtp:markov_head.rnn_proj.weight",   DType::BF16, 3ull * mtp_R * mtp_rnn_in);
        validate_tensor(mtp_markov_rnn_b_, "mtp:markov_head.rnn_proj.bias",     DType::BF16, 3ull * mtp_R);
        validate_tensor(mtp_markov_hid_w_, "mtp:markov_head.hidden_out.weight", DType::BF16, D_sz_v * mtp_R);
        validate_tensor(mtp_markov_hid_b_, "mtp:markov_head.hidden_out.bias",   DType::BF16, D_sz_v);

        mtp_blocks_.resize(mtp_num_layers_);
        mtp_states_.resize(mtp_num_layers_);
        for (int b = 0; b < mtp_num_layers_; ++b) {
            std::string lp = "layers." + std::to_string(b) + ".";
            DraftBlockWeights& bw = mtp_blocks_[b];
            bw.is_sliding          = (mtp_local.count(b) > 0);
            bw.dflare_norm         = mtp_store_.get(lp + "dflare_norm.weight");
            bw.input_layernorm     = mtp_store_.get(lp + "input_layernorm.weight");
            bw.post_attn_layernorm = mtp_store_.get(lp + "post_attention_layernorm.weight");
            bw.q_proj              = mtp_store_.get(lp + "self_attn.q_proj.weight");
            bw.k_proj              = mtp_store_.get(lp + "self_attn.k_proj.weight");
            bw.v_proj              = mtp_store_.get(lp + "self_attn.v_proj.weight");
            bw.o_proj              = mtp_store_.get(lp + "self_attn.o_proj.weight");
            bw.k_proj_ctx          = mtp_store_.get(lp + "self_attn.k_proj_ctx.weight");
            bw.v_proj_ctx          = mtp_store_.get(lp + "self_attn.v_proj_ctx.weight");
            bw.q_norm              = mtp_store_.get(lp + "self_attn.q_norm.weight");
            bw.k_norm              = mtp_store_.get(lp + "self_attn.k_norm.weight");
            bw.k_norm_ctx          = mtp_store_.get(lp + "self_attn.k_norm_ctx.weight");
            bw.gate_proj           = mtp_store_.get(lp + "mlp.gate_proj.weight");
            bw.up_proj             = mtp_store_.get(lp + "mlp.up_proj.weight");
            bw.down_proj           = mtp_store_.get(lp + "mlp.down_proj.weight");

            validate_tensor(bw.dflare_norm,         "mtp:" + lp + "dflare_norm.weight",              DType::BF16, D_sz_v);
            validate_tensor(bw.input_layernorm,     "mtp:" + lp + "input_layernorm.weight",          DType::BF16, D_sz_v);
            validate_tensor(bw.post_attn_layernorm, "mtp:" + lp + "post_attention_layernorm.weight", DType::BF16, D_sz_v);
            validate_tensor(bw.q_proj,              "mtp:" + lp + "self_attn.q_proj.weight",         DType::BF16, static_cast<size_t>(q_dim_u) * D_sz_v);
            validate_tensor(bw.k_proj,              "mtp:" + lp + "self_attn.k_proj.weight",         DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.v_proj,              "mtp:" + lp + "self_attn.v_proj.weight",         DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.o_proj,              "mtp:" + lp + "self_attn.o_proj.weight",         DType::BF16, D_sz_v * static_cast<size_t>(q_dim_u));
            validate_tensor(bw.k_proj_ctx,          "mtp:" + lp + "self_attn.k_proj_ctx.weight",     DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.v_proj_ctx,          "mtp:" + lp + "self_attn.v_proj_ctx.weight",     DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.q_norm,              "mtp:" + lp + "self_attn.q_norm.weight",         DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.k_norm,              "mtp:" + lp + "self_attn.k_norm.weight",         DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.k_norm_ctx,          "mtp:" + lp + "self_attn.k_norm_ctx.weight",     DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.gate_proj,           "mtp:" + lp + "mlp.gate_proj.weight",            DType::BF16, mtp_I * D_sz_v);
            validate_tensor(bw.up_proj,             "mtp:" + lp + "mlp.up_proj.weight",              DType::BF16, mtp_I * D_sz_v);
            validate_tensor(bw.down_proj,           "mtp:" + lp + "mlp.down_proj.weight",            DType::BF16, D_sz_v * mtp_I);

            DraftBlockState& bs = mtp_states_[b];
            bs.is_sliding = bw.is_sliding;
            bs.kv_cap = bs.is_sliding ? std::max(1, std::min(max_seq_len_, sliding_window_)) : full_kv_cap_;
            size_t dkv_sz = static_cast<size_t>(bs.kv_cap) * kv_dim * sizeof(uint16_t);
            bs.k_cache = ctx_.alloc_private(dkv_sz);
            bs.v_cache = ctx_.alloc_private(dkv_sz);
            kv_bytes += 2 * dkv_sz;
        }

        // Per-visit conv tapes of 4 steps, so a rollback needs no replay (about 15.3 MB in total).
        for (auto& vs : visit_states_) {
            vs.tape_k    = ctx_.alloc_private(4ull * 3ull * kv_dim * sizeof(float));
            vs.tape_v    = ctx_.alloc_private(4ull * 3ull * kv_dim * sizeof(float));
            vs.tape_attn = ctx_.alloc_private(4ull * 3ull * hidden_size_ * sizeof(float));
            vs.tape_mlp  = ctx_.alloc_private(4ull * 3ull * hidden_size_ * sizeof(float));
            kv_bytes += 4ull * 3ull * (2 * kv_dim + 2 * hidden_size_) * sizeof(float);
        }

        size_t C_sz = static_cast<size_t>(chunk_size_);
        size_t D_sz = static_cast<size_t>(hidden_size_);
        for (int c = 0; c < 4; ++c) buf_mtp_cap_[c] = ctx_.alloc_private(C_sz * D_sz * sizeof(float));
        buf_mtp_mix_           = ctx_.alloc_private(C_sz * D_sz * sizeof(float));
        buf_mtp_markov_ctx_    = ctx_.alloc_private(D_sz * sizeof(float));
        buf_mtp_h_             = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_res_           = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_normed_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_k_self_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * kv_dim * sizeof(uint16_t));
        buf_mtp_v_self_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * kv_dim * sizeof(uint16_t));
        buf_mtp_mlp_g_         = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * mtp_inter_ * sizeof(float));
        buf_mtp_mlp_u_         = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * mtp_inter_ * sizeof(float));
        buf_mtp_rnn_in_        = ctx_.alloc_private((2ull * mtp_markov_rank_ + 2ull * D_sz) * sizeof(float));
        buf_mtp_rnn_out_       = ctx_.alloc_private(3ull * mtp_markov_rank_ * sizeof(float));
        buf_mtp_rnn_state_     = ctx_.alloc_private(static_cast<size_t>(mtp_markov_rank_) * sizeof(float));
        buf_mtp_signal_        = ctx_.alloc_private(static_cast<size_t>(mtp_markov_rank_) * sizeof(float));
        buf_mtp_eff_h_         = ctx_.alloc_private(D_sz * sizeof(float));
        buf_mtp_tok_ring_      = ctx_.alloc_shared(8 * sizeof(uint32_t));
        buf_mtp_verify_logits_ = ctx_.alloc_private(4ull * unpadded_vocab_size_ * sizeof(float));
        mtp_loaded_ = true;
    }

    // Scratch buffers, packed into a single phase-aliased PlacementArena (MTLHeapTypePlacement).
    // Phase 0x1: trunk/residual persistent across sublayers
    // Phase 0x2: attention sublayer (disjoint from MoE)
    // Phase 0x4: MoE sublayer (disjoint from attention)
    // Phase 0x8: LM-head argmax scratch
    size_t C = static_cast<size_t>(chunk_size_);
    size_t D = static_cast<size_t>(hidden_size_);
    size_t q_dim = static_cast<size_t>(num_heads_) * head_dim_;

    buf_token_ids_ = ctx_.alloc_shared(C * sizeof(int));
    constexpr uint64_t kPhTrunk = 0x7ull; // live across trunk, attention, and MoE
    constexpr uint64_t kPhAttn  = 0x2ull;
    constexpr uint64_t kPhMoe   = 0x4ull;
    constexpr uint64_t kPhHead  = 0x8ull;

    const size_t ctrl_rows = std::max<size_t>(3ull * C, 24u);
    const uint32_t h_x            = scratch_arena_.declare("x",            C * D * sizeof(float), kPhTrunk);
    const uint32_t h_entry_x      = scratch_arena_.declare("entry_x",      C * D * sizeof(float), kPhTrunk);
    const uint32_t h_closed       = scratch_arena_.declare("closed",       6ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_entry_closed = scratch_arena_.declare("entry_closed", 4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_msg_bank     = scratch_arena_.declare("msg_bank",     4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_msg_out      = scratch_arena_.declare("msg_out",      4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_read_out     = scratch_arena_.declare("read_out",     3ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_proj_out     = scratch_arena_.declare("proj_out",     C * D * sizeof(float), kPhTrunk);
    const uint32_t h_residual     = scratch_arena_.declare("residual",     C * D * sizeof(float), kPhTrunk);
    const uint32_t h_ctrl_cat     = scratch_arena_.declare("ctrl_cat",     ctrl_rows * 2ull * D * sizeof(float), kPhTrunk);
    const uint32_t h_ctrl_state   = scratch_arena_.declare("ctrl_state",   ctrl_rows * static_cast<size_t>(gate_rank_) * sizeof(float), kPhTrunk);

    const size_t in_proj_tmp_elems = 2ull * q_dim + 2ull * kv_dim + static_cast<size_t>(num_heads_) * d_rel_
                                   + static_cast<size_t>(num_heads_) + 8ull * static_cast<size_t>(num_kv_heads_) + 256ull;
    const uint32_t h_q_in          = scratch_arena_.declare("q_in",          C * D * sizeof(float), kPhAttn);
    const uint32_t h_k_in          = scratch_arena_.declare("k_in",          C * D * sizeof(float), kPhAttn);
    const uint32_t h_v_in          = scratch_arena_.declare("v_in",          C * D * sizeof(float), kPhAttn);
    const uint32_t h_q_lin         = scratch_arena_.declare("q_lin",         C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_k_lin         = scratch_arena_.declare("k_lin",         C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_v_lin         = scratch_arena_.declare("v_lin",         C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_k_conv        = scratch_arena_.declare("k_conv",        C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_v_conv        = scratch_arena_.declare("v_conv",        C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_dyn_w_k       = scratch_arena_.declare("dyn_w_k",       C * num_kv_heads_ * 4 * sizeof(float), kPhAttn);
    const uint32_t h_dyn_w_v       = scratch_arena_.declare("dyn_w_v",       C * num_kv_heads_ * 4 * sizeof(float), kPhAttn);
    const uint32_t h_r_lin         = scratch_arena_.declare("r_lin",         C * num_heads_ * d_rel_ * sizeof(float), kPhAttn);
    const uint32_t h_sink          = scratch_arena_.declare("sink",          C * num_heads_ * sizeof(float), kPhAttn);
    const uint32_t h_gate          = scratch_arena_.declare("gate",          C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_q_ready       = scratch_arena_.declare("q_ready",       C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_r_ready       = scratch_arena_.declare("r_ready",       C * num_heads_ * d_rel_ * sizeof(float), kPhAttn);
    const uint32_t h_profiles      = scratch_arena_.declare("profiles",      C * num_heads_ * rel_extent_ * sizeof(float), kPhAttn);
    const uint32_t h_attn_out      = scratch_arena_.declare("attn_out",      C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_attn_part_o   = scratch_arena_.declare("attn_part_o",   16ull * static_cast<size_t>(num_heads_) * 32ull * static_cast<size_t>(head_dim_) * sizeof(float), kPhAttn);
    const uint32_t h_attn_part_lse = scratch_arena_.declare("attn_part_lse", 16ull * static_cast<size_t>(num_heads_) * 32ull * sizeof(float), kPhAttn);
    const uint32_t h_in_proj_tmp   = scratch_arena_.declare("in_proj_tmp",   in_proj_tmp_elems * sizeof(float), kPhAttn);
    const uint32_t h_m4_q_f16      = scratch_arena_.declare("m4_q_f16",      C * std::max(D, q_dim) * sizeof(uint16_t), kPhAttn);
    const uint32_t h_m4_k_f16      = scratch_arena_.declare("m4_k_f16",      C * D * sizeof(uint16_t), kPhAttn);
    const uint32_t h_m4_v_f16      = scratch_arena_.declare("m4_v_f16",      C * D * sizeof(uint16_t), kPhAttn);

    const bool need_act_q_bufs = (has_nvfp4_experts || has_mxfp8_experts);
    const size_t max_moe_items = (C * static_cast<size_t>(top_k_)) / 32ull + static_cast<size_t>(num_experts_) + 16ull;
    const uint32_t h_router_logits = scratch_arena_.declare("router_logits", C * num_experts_ * sizeof(float), kPhMoe);
    const uint32_t h_ffn_in        = scratch_arena_.declare("ffn_in",        C * D * sizeof(float), kPhMoe);
    const uint32_t h_ffn_f16       = scratch_arena_.declare("ffn_f16",       C * D * sizeof(uint16_t), kPhMoe);
    const uint32_t h_ffn_q         = scratch_arena_.declare("ffn_q",         need_act_q_bufs ? (C * D * sizeof(float)) : 16ull, kPhMoe);
    const uint32_t h_ffn_outer     = scratch_arena_.declare("ffn_outer",     need_act_q_bufs ? (C * sizeof(float)) : 16ull, kPhMoe);
    const uint32_t h_top_idx       = scratch_arena_.declare("top_idx",       C * top_k_ * sizeof(uint32_t), kPhMoe);
    const uint32_t h_top_w         = scratch_arena_.declare("top_w",         C * top_k_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_mid       = scratch_arena_.declare("moe_mid",       C * top_k_ * moe_inter_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_mid_q     = scratch_arena_.declare("moe_mid_q",     need_act_q_bufs ? (C * top_k_ * moe_inter_ * sizeof(float)) : 16ull, kPhMoe);
    const uint32_t h_moe_mid_outer = scratch_arena_.declare("moe_mid_outer", need_act_q_bufs ? (C * top_k_ * sizeof(float)) : 16ull, kPhMoe);
    const uint32_t h_moe_out       = scratch_arena_.declare("moe_out",       C * D * sizeof(float), kPhMoe);
    const uint32_t h_moe_exp_cnt   = scratch_arena_.declare("moe_exp_cnt",   static_cast<size_t>(num_experts_) * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_exp_off   = scratch_arena_.declare("moe_exp_off",   static_cast<size_t>(num_experts_) * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_sorted    = scratch_arena_.declare("moe_sorted",    C * top_k_ * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_items     = scratch_arena_.declare("moe_items",     max_moe_items * 4ull * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_n_items   = scratch_arena_.declare("moe_n_items",   16ull, kPhMoe);
    const uint32_t h_moe_slot_out  = scratch_arena_.declare("moe_slot_out",  C * top_k_ * D * sizeof(float), kPhMoe);

    // Keep argmax_parts non-aliasing with kPhTrunk (buf_read_out_) because inkling_qmm_dyn_argmax reads
    // buf_read_out_ while writing buf_argmax_parts_ simultaneously.
    const uint32_t h_argmax_parts  = scratch_arena_.declare("argmax_parts",  4ull * 1024ull * 8ull, kPhTrunk | kPhHead);

    scratch_arena_.finalize((id<MTLDevice>)ctx_.device(), /*untracked=*/false);
    if (scratch_arena_.heap() != nil) {
        ctx_.add_resident_allocations({scratch_arena_.heap()}, /*commit_now=*/true);
    }

    buf_x_             = scratch_arena_.buffer(h_x);
    buf_entry_x_       = scratch_arena_.buffer(h_entry_x);
    buf_closed_        = scratch_arena_.buffer(h_closed);
    buf_entry_closed_  = scratch_arena_.buffer(h_entry_closed);
    buf_msg_bank_      = scratch_arena_.buffer(h_msg_bank);
    buf_msg_out_       = scratch_arena_.buffer(h_msg_out);
    buf_read_out_      = scratch_arena_.buffer(h_read_out);
    buf_ctrl_cat_      = scratch_arena_.buffer(h_ctrl_cat);
    buf_ctrl_state_    = scratch_arena_.buffer(h_ctrl_state);
    buf_q_in_          = scratch_arena_.buffer(h_q_in);
    buf_k_in_          = scratch_arena_.buffer(h_k_in);
    buf_v_in_          = scratch_arena_.buffer(h_v_in);
    buf_q_lin_         = scratch_arena_.buffer(h_q_lin);
    buf_k_lin_         = scratch_arena_.buffer(h_k_lin);
    buf_v_lin_         = scratch_arena_.buffer(h_v_lin);
    buf_k_conv_        = scratch_arena_.buffer(h_k_conv);
    buf_v_conv_        = scratch_arena_.buffer(h_v_conv);
    buf_dyn_w_k_       = scratch_arena_.buffer(h_dyn_w_k);
    buf_dyn_w_v_       = scratch_arena_.buffer(h_dyn_w_v);
    buf_router_logits_ = scratch_arena_.buffer(h_router_logits);
    buf_r_lin_         = scratch_arena_.buffer(h_r_lin);
    buf_sink_          = scratch_arena_.buffer(h_sink);
    buf_gate_          = scratch_arena_.buffer(h_gate);
    buf_q_ready_       = scratch_arena_.buffer(h_q_ready);
    buf_r_ready_       = scratch_arena_.buffer(h_r_ready);
    buf_profiles_      = scratch_arena_.buffer(h_profiles);
    buf_attn_out_      = scratch_arena_.buffer(h_attn_out);
    buf_attn_part_o_   = scratch_arena_.buffer(h_attn_part_o);
    buf_attn_part_lse_ = scratch_arena_.buffer(h_attn_part_lse);
    buf_in_proj_tmp_   = scratch_arena_.buffer(h_in_proj_tmp);
    buf_proj_out_      = scratch_arena_.buffer(h_proj_out);
    buf_residual_      = scratch_arena_.buffer(h_residual);
    buf_ffn_in_        = scratch_arena_.buffer(h_ffn_in);
    buf_ffn_f16_       = scratch_arena_.buffer(h_ffn_f16);
    buf_ffn_q_         = scratch_arena_.buffer(h_ffn_q);
    buf_ffn_outer_     = scratch_arena_.buffer(h_ffn_outer);
    buf_top_idx_       = scratch_arena_.buffer(h_top_idx);
    buf_top_w_         = scratch_arena_.buffer(h_top_w);
    buf_moe_mid_       = scratch_arena_.buffer(h_moe_mid);
    buf_moe_mid_q_     = scratch_arena_.buffer(h_moe_mid_q);
    buf_moe_mid_outer_ = scratch_arena_.buffer(h_moe_mid_outer);
    buf_moe_out_       = scratch_arena_.buffer(h_moe_out);
    buf_moe_exp_cnt_   = scratch_arena_.buffer(h_moe_exp_cnt);
    buf_moe_exp_off_   = scratch_arena_.buffer(h_moe_exp_off);
    buf_moe_sorted_    = scratch_arena_.buffer(h_moe_sorted);
    buf_moe_items_     = scratch_arena_.buffer(h_moe_items);
    buf_moe_n_items_   = scratch_arena_.buffer(h_moe_n_items);
    buf_moe_slot_out_  = scratch_arena_.buffer(h_moe_slot_out);
    buf_logits_        = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * sizeof(float));
    buf_argmax_parts_  = scratch_arena_.buffer(h_argmax_parts);
    buf_argmax_out_    = ctx_.alloc_shared(4 * sizeof(uint32_t));
    buf_m4_q_f16_      = scratch_arena_.buffer(h_m4_q_f16);
    buf_m4_k_f16_      = scratch_arena_.buffer(h_m4_k_f16);
    buf_m4_v_f16_      = scratch_arena_.buffer(h_m4_v_f16);

    // ModelInfo
    info_.arch = "inkling2";
    info_.model_dir = model_dir;
    {
        std::string desc = summarize_quant_specs(loaded_specs);
        if (has_nvfp4_experts && has_mxfp8_experts) desc += " + NVFP4/MXFP8 MoE";
        else if (has_nvfp4_experts)                 desc += " + NVFP4 MoE";
        else if (has_mxfp8_experts)                 desc += " + MXFP8 MoE";
        if (is_omlx)                  desc += " [oMLX]";
        else if (!quant_bits.empty()) desc += " [MTPLX]";
        else                          desc += " [Official]";
        if (metal4_nax_active_)       desc += " + M4-NAX";
        if (mtp_loaded_)              desc += " + MTP(d=" + std::to_string(mtp_depth_) + ")";
        (void)has_affine_experts;
        info_.quant_desc = std::move(desc);
    }
    info_.vocab_size = unpadded_vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = static_cast<int>(visit_order_.size());
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + mtp_store_.total_mapped_bytes();
    info_.kv_cache_bytes = kv_bytes;

    if (cfg.contains("eos_token_id")) {
        const auto& e = cfg["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    }
    if (info_.eos_token_ids.empty()) info_.eos_token_ids = {200006, 200010, 199999};

    reset();

    auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Inkling2Model::~Inkling2Model() {
    wait_pending_save();
    if (mem_shedder_id_ != 0) {
        MemoryGovernor::instance().unregister_shedder(mem_shedder_id_);
        mem_shedder_id_ = 0;
    }
    clear_ram_snapshots();
    if (scratch_arena_.heap() != nil) {
        ctx_.remove_resident_allocations({scratch_arena_.heap()}, /*commit_now=*/true);
    }
}

void Inkling2Model::reset() {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& vs : visit_states_) {
            id<MTLBuffer> ck = vs.conv_k, cv = vs.conv_v, ca = vs.conv_attn, cm = vs.conv_mlp;
            [blit fillBuffer:ck range:NSMakeRange(0, ck.length) value:0];
            [blit fillBuffer:cv range:NSMakeRange(0, cv.length) value:0];
            [blit fillBuffer:ca range:NSMakeRange(0, ca.length) value:0];
            [blit fillBuffer:cm range:NSMakeRange(0, cm.length) value:0];
        }
        if (buf_mtp_markov_ctx_ != nil) {
            id<MTLBuffer> mc = buf_mtp_markov_ctx_;
            [blit fillBuffer:mc range:NSMakeRange(0, mc.length) value:0];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling reset error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    pos_ = 0;
    mtp_pos_ = 0;
    token_history_.clear();
}

bool Inkling2Model::rewind_to(int target_pos) {
    if (target_pos < 0 || target_pos > pos_) return false;
    if (target_pos == pos_) return true;
    if (target_pos == 0) {
        reset();
        return true;
    }
    if (static_cast<int>(token_history_.size()) <= target_pos) return false;
    service_snapshot_pressure_and_volatility();
    std::vector<int> prefix(token_history_.begin(), token_history_.begin() + target_pos);
    // Verify an exact, non-purged RAM snapshot exists at `target_pos` before calling
    // restore_best_ram_snapshot (which matches snapshots strictly shorter than target_tokens
    // and would otherwise mutate live state back to an earlier snapshot on miss).
    bool has_exact = false;
    for (auto& s : ram_snapshots_) {
        if (!s.valid || s.state_buf == nil || s.position != target_pos) continue;
        if (s.tokens != prefix) continue;
        if (!state_bank::pin_buffer_nonvolatile(s.state_buf)) {
            state_bank::discard_and_release_buffer(s.state_buf);
            s.valid = false;
            continue;
        }
        has_exact = true;
        break;
    }
    if (!has_exact) return false;
    std::vector<int> target_with_next(token_history_.begin(), token_history_.begin() + target_pos + 1);
    std::vector<int> restored;
    const int got = restore_best_ram_snapshot(target_with_next, restored);
    return got == target_pos;
}

void Inkling2Model::encode_f32_to_f16(
    id enc_id, id src_buf, size_t src_off, id dst_buf, size_t dst_off, uint32_t count
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_f32_to_f16_];
    bind_buffers(enc, {{src_buf, src_off}, {dst_buf, dst_off}});
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_embed_norm(id enc_id, id ids_buf, id out_buf, uint32_t M) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t D = static_cast<uint32_t>(hidden_size_);
    InkEmbedParams ep{M, D, rms_eps_, static_cast<uint32_t>(vocab_size_)};
    if (embed_.qspec.is_bf16()) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_embed_];
        bind_buffers(enc, {embed_.w, embed_norm_, ids_buf, out_buf});
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    } else {
        id pso = get_dyn_pso(pso_dyn_embed_cache_, "inkling_embed_dyn_norm",
                             embed_.qspec.scheme_code(), embed_.is_aligned16());
        const TensorView& sv = embed_.qspec.is_unquantized() ? embed_.w : embed_.s;
        const TensorView& bv = embed_.qspec.is_unquantized() ? embed_.w : embed_.b;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {embed_.w, sv, bv, embed_norm_, ids_buf, out_buf});
        [enc setBytes:&ep length:sizeof(ep) atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_linear(
    id enc_id, const LinearWeight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, bool add_res, id x_f16_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t qs = w.qspec.scheme_code();
    const bool a16 = w.is_aligned16();
    const bool k_mult32 = ((w.in_dim % 32u) == 0u);

    if (w.qspec.is_bf16() && !(metal4_nax_active_ && x_f16_buf != nil && M > 48u && k_mult32)) {
        encode_dense_mat(enc_id, w.w, /*is_f32=*/false, w.out_dim, w.in_dim, x_buf, x_off, y_buf, y_off, M, add_res);
        return;
    }

    size_t w_off = w.w.offset;
    uint32_t align_ctrl = 0u;
    if (k_mult32) {
        resolve_aligned4(w.w, static_cast<uint32_t>(w.qspec.row_bytes(w.in_dim)), w_off, align_ctrl);
    }
    QmmParams p{M, w.out_dim, w.in_dim, (add_res ? 1u : 0u) | (align_ctrl << 1u)};
    const TensorView& sv = w.qspec.is_unquantized() ? w.w : w.s;
    const TensorView& bv = w.qspec.is_unquantized() ? w.w : w.b;

    // M5 Metal 4.0 NAX tiled dynamic prefill (BM=64, BN=64, BK=64) when caller supplied FP16-cast X.
    if (metal4_nax_active_ && x_f16_buf != nil && M > 48u && k_mult32) {
        id pso = get_m4_lin_pso(qs, a16);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_f16_buf, 0}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), ceil_div(M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (M > 8u && k_mult32) {
        if (x_f16_buf != nil) {
            id pso = get_dyn_pso(pso_dyn_lin_tiled64_f16x_cache_, "inkling_qmm_dyn_tiled64_f16x", qs, a16);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_f16_buf, 0}, {y_buf, y_off}});
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        id pso = get_dyn_pso(pso_dyn_lin_tiled64_cache_, "inkling_qmm_dyn_tiled64", qs, a16);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), ceil_div(M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (M > 1u && k_mult32) {
        id pso = get_dyn_pso(pso_dyn_lin_m8_fast_cache_, "inkling_qmm_dyn_m8_fast", qs, a16);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    id pso = get_dyn_pso(pso_dyn_lin_f32_cache_, "inkling_qmm_dyn_f32", qs, a16);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void Inkling2Model::encode_dense_mat(
    id enc_id, const TensorView& w, bool is_f32, uint32_t out_dim, uint32_t in_dim,
    id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    size_t w_off = w.offset;
    uint32_t align_ctrl = 0u;
    if ((in_dim & 3u) == 0u) {
        resolve_aligned4(w, in_dim * (is_f32 ? 4u : 2u), w_off, align_ctrl);
    }
    QmmParams p{M, out_dim, in_dim, (add_res ? 1u : 0u) | (align_ctrl << 1u)};
    if (M > 8u && (in_dim % 32u == 0u)) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(is_f32 ? pso_qmm_f32w_tiled_ : pso_qmm_bf16_tiled_)];
        bind_buffers(enc, {{w.buffer, w_off}, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(out_dim, 32u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M > 1u && (in_dim % 32u == 0u)) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(is_f32 ? pso_qmm_f32w_b4_ : pso_qmm_bf16_b4_)];
        bind_buffers(enc, {{w.buffer, w_off}, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(out_dim, 32u), ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(is_f32 ? pso_qmm_f32w_ : pso_qmm_bf16_)];
    bind_buffers(enc, {{w.buffer, w_off}, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(out_dim, 16u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void Inkling2Model::encode_bf16_mat(
    id enc_id, const TensorView& w, uint32_t out_dim, uint32_t in_dim,
    id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    encode_dense_mat(enc_id, w, /*is_f32=*/false, out_dim, in_dim, x_buf, x_off, y_buf, y_off, M, add_res);
}

void Inkling2Model::encode_copy(id enc_id, id src, size_t src_off, id dst, size_t dst_off, uint32_t count) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_rmsnorm(id enc_id, id x_buf, size_t x_off, const TensorView& w, id y_buf, size_t y_off, uint32_t M) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
    bind_buffers(enc, {{x_buf, x_off}, w, {y_buf, y_off}});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_dyn_lmhead_argmax(
    id enc_id, const LinearWeight& w, id x_buf, size_t x_off,
    uint32_t M, id out_tok_buf, size_t out_tok_off
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t V = w.out_dim;

    if (!w.qspec.is_bf16() && (w.in_dim % 32u) == 0u && M >= 1u && M <= 4u) {
        const uint32_t qs = w.qspec.scheme_code();
        const bool a16 = w.is_aligned16();
        const TensorView& sv = w.qspec.is_unquantized() ? w.w : w.s;
        const TensorView& bv = w.qspec.is_unquantized() ? w.w : w.b;
        const uint32_t n_tg = std::min<uint32_t>(1024u, ceil_div(V, (M > 1u) ? 64u : 16u));
        size_t w_off = w.w.offset;
        uint32_t align_ctrl = 0u;
        resolve_aligned4(w.w, static_cast<uint32_t>(w.qspec.row_bytes(w.in_dim)), w_off, align_ctrl);
        InkArgmaxParams ap{M, V, w.in_dim, logit_softcap_, align_ctrl};
        if (M > 1u) {
            id pso = get_dyn_pso(pso_dyn_lin_m8_argmax_cache_, "inkling_qmm_dyn_m8_argmax", qs, a16);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_buf, x_off}, buf_argmax_parts_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id pso = get_dyn_pso(pso_dyn_lin_argmax_cache_, "inkling_qmm_dyn_argmax", qs, a16);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {{w.w.buffer, w_off}, sv, bv, {x_buf, x_off}, buf_argmax_parts_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        bind_buffers(enc, {buf_argmax_parts_, {out_tok_buf, out_tok_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Fallback for BF16 or M > 4 unembed
    id logit_dst = (M > 1u && buf_mtp_verify_logits_ != nil) ? buf_mtp_verify_logits_ : buf_logits_;
    encode_linear(enc, w, x_buf, x_off, logit_dst, 0, M);
    barrier();
    if (logit_softcap_ > 0.0f) {
        uint32_t total_logits = M * V;
        SoftcapParams sc{total_logits, logit_softcap_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_softcap_];
        [enc setBuffer:(id<MTLBuffer>)logit_dst offset:0 atIndex:0];
        [enc setBytes:&sc length:sizeof(sc) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(total_logits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }
    uint32_t n_tg = 128u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
    bind_buffers(enc, {logit_dst, buf_argmax_parts_});
    [enc setBytes:&V length:sizeof(V) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
    bind_buffers(enc, {buf_argmax_parts_, {out_tok_buf, out_tok_off}});
    [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Inkling2Model::encode_ctrl_norm_group(
    id enc_id, const LayerWeights& lw, int count,
    id const x_bufs[3], const size_t x_offs[3], const size_t msg_offs[3],
    const TensorView* const norms[3], id const dst_bufs[3],
    const int ctrl_indices[3], uint32_t M
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t D = static_cast<uint32_t>(hidden_size_);
    const uint32_t R = static_cast<uint32_t>(gate_rank_);
    CtrlParams cp{M, D, R, rms_eps_, 0u, 0u};

    if (M <= 8u) {
        const size_t cat_stride   = static_cast<size_t>(M) * 2ull * D * sizeof(float);
        const size_t state_stride = static_cast<size_t>(M) * R * sizeof(float);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_prep_];
        for (int s = 0; s < count; ++s) {
            bind_buffers(enc, {{x_bufs[s], x_offs[s]}, {buf_msg_out_, msg_offs[s]},
                               {buf_ctrl_cat_, s * cat_stride}});
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_down_small_];
        for (int s = 0; s < count; ++s) {
            const int c = ctrl_indices[s];
            size_t dw_off = lw.ctrl[c].down.offset;
            uint32_t dw_ac = 0u;
            resolve_aligned4(lw.ctrl[c].down, 2u * D * 2u, dw_off, dw_ac);
            CtrlParams dcp{M, D, R, rms_eps_, dw_ac, 0u};
            bind_buffers(enc, {{buf_ctrl_cat_, s * cat_stride}, {lw.ctrl[c].down.buffer, dw_off},
                               {buf_ctrl_state_, s * state_stride}});
            [enc setBytes:&dcp length:sizeof(dcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(R, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_up_small_];
        for (int s = 0; s < count; ++s) {
            const int c = ctrl_indices[s];
            size_t fw_off = lw.ctrl[c].forget.offset, gw_off = lw.ctrl[c].gain.offset;
            uint32_t fw_ac = 0u, gw_ac = 0u;
            resolve_aligned4(lw.ctrl[c].forget, R * 2u, fw_off, fw_ac);
            resolve_aligned4(lw.ctrl[c].gain,   R * 2u, gw_off, gw_ac);
            CtrlParams ucp{M, D, R, rms_eps_, fw_ac, gw_ac};
            bind_buffers(enc, {{x_bufs[s], x_offs[s]}, {buf_msg_out_, msg_offs[s]},
                               {buf_ctrl_state_, s * state_stride},
                               {lw.ctrl[c].forget.buffer, fw_off},
                               {lw.ctrl[c].gain.buffer, gw_off}, {dst_bufs[s], 0}});
            [enc setBytes:&ucp length:sizeof(ucp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        barrier();

        for (int s = 0; s < count; ++s) {
            encode_rmsnorm(enc, dst_bufs[s], 0, *norms[s], dst_bufs[s], 0, M);
        }
        barrier();
        return;
    }

    // Prefill (M > 8): run all `count` (1 or 3) controllers concurrently per stage (cuts 6 barriers/layer!).
    const size_t cat_stride   = static_cast<size_t>(M) * 2ull * D * sizeof(float);
    const size_t state_stride = static_cast<size_t>(M) * R * sizeof(float);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_prep_];
    for (int s = 0; s < count; ++s) {
        bind_buffers(enc, {{x_bufs[s], x_offs[s]}, {buf_msg_out_, msg_offs[s]},
                           {buf_ctrl_cat_, s * cat_stride}});
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    for (int s = 0; s < count; ++s) {
        const int c = ctrl_indices[s];
        encode_bf16_mat(enc, lw.ctrl[c].down, R, 2u * D, buf_ctrl_cat_, s * cat_stride,
                        buf_ctrl_state_, s * state_stride, M);
    }
    barrier();

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_up_tiled_];
    for (int s = 0; s < count; ++s) {
        const int c = ctrl_indices[s];
        size_t fw_off = lw.ctrl[c].forget.offset, gw_off = lw.ctrl[c].gain.offset;
        uint32_t fw_ac = 0u, gw_ac = 0u;
        resolve_aligned4(lw.ctrl[c].forget, R * 2u, fw_off, fw_ac);
        resolve_aligned4(lw.ctrl[c].gain,   R * 2u, gw_off, gw_ac);
        CtrlParams ucp{M, D, R, rms_eps_, fw_ac, gw_ac};
        bind_buffers(enc, {{x_bufs[s], x_offs[s]}, {buf_msg_out_, msg_offs[s]},
                           {buf_ctrl_state_, s * state_stride},
                           {lw.ctrl[c].forget.buffer, fw_off},
                           {lw.ctrl[c].gain.buffer, gw_off}, {dst_bufs[s], 0}});
        [enc setBytes:&ucp length:sizeof(ucp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier();

    for (int s = 0; s < count; ++s) {
        encode_rmsnorm(enc, dst_bufs[s], 0, *norms[s], dst_bufs[s], 0, M);
    }
    barrier();
}

struct Inkling2Model::ProfCtx {
    enum Cat : int {
        EMBED = 0, ATTN_RES_CTRL, ATTN_PROJ_IN, SCONV_KV, QKV_PREP_REL,
        ATTN_CORE, ATTN_PROJ_OUT, MLP_IN_CTRL, MOE_ROUTER_SORT,
        MOE_W13, MOE_W2_RED, LM_HEAD, MTP_OBS, MTP_PROP, N_CATS
    };
    static constexpr const char* kNames[N_CATS] = {
        "embed", "attn_res_ctrl", "attn_proj_in", "sconv_kv", "qkv_prep_rel",
        "attention", "attn_proj_out", "mlp_in_ctrl", "moe_router_sort",
        "moe_w13", "moe_w2_red", "lm_head", "mtp_observe", "mtp_propose"
    };
    MetalContext* ctx = nullptr;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    int cur_cat = EMBED;
    double ms[N_CATS] = {};
    double tot = 0.0;
    std::vector<std::pair<int, id<MTLCommandBuffer>>> cbs;

    void drain() {
        if (cbs.empty()) return;
        [cbs.back().second waitUntilCompleted];
        for (auto& [c, b] : cbs) {
            if (b.error) {
                throw std::runtime_error(std::string("Metal prof error: ") + [[b.error localizedDescription] UTF8String]);
            }
            double dt = (b.GPUEndTime - b.GPUStartTime) * 1000.0;
            if (dt > 0.0) { ms[c] += dt; tot += dt; }
        }
        cbs.clear();
    }

    void mark(int next_cat) {
        if (enc != nil) {
            [enc endEncoding];
            [cb commit];
            cbs.push_back({cur_cat, cb});
            enc = nil;
            cb = nil;
            if (cbs.size() >= 32u) drain();
        }
        cur_cat = next_cat;
        cb = (id<MTLCommandBuffer>)ctx->new_command_buffer();
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }

    void finish_and_print(const char* tag, int M, int start_pos) {
        if (enc != nil) {
            [enc endEncoding];
            [cb commit];
            cbs.push_back({cur_cat, cb});
            enc = nil;
            cb = nil;
        }
        drain();
        if (tot <= 0.0) return;
        std::fprintf(stderr, "[INK_PROF] %s M=%d pos=%d total_gpu=%.2f ms |", tag, M, start_pos, tot);
        for (int i = 0; i < N_CATS; ++i) {
            if (ms[i] > 0.005) std::fprintf(stderr, " %s=%.2f", kNames[i], ms[i]);
        }
        std::fprintf(stderr, "\n");
    }
};

static bool ink_prof_enabled() {
    static const bool en = (std::getenv("MOMETAL_INK_PROFILE") != nullptr &&
                            std::string(std::getenv("MOMETAL_INK_PROFILE")) == "1");
    return en;
}

void Inkling2Model::encode_chunk(
    id enc_id, int M_int, int start_pos, bool compute_logits, bool compute_argmax,
    bool verify_all_logits, bool save_conv_tape, bool capture_mtp, ProfCtx* prof, bool skip_logits
) {
    id<MTLComputeCommandEncoder> enc = prof ? prof->enc : (id<MTLComputeCommandEncoder>)enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto stage = [&](int cat) {
        if (prof) {
            prof->mark(cat);
            enc = prof->enc;
        }
    };
    uint32_t M = static_cast<uint32_t>(M_int);
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t MD = M * D;
    size_t MD_bytes = static_cast<size_t>(MD) * sizeof(float);
    uint32_t closed_stride = static_cast<uint32_t>(chunk_size_) * D;
    size_t closed_stride_bytes = static_cast<size_t>(closed_stride) * sizeof(float);
    float inv_sqrt_D = 1.0f / std::sqrt(static_cast<float>(D));
    float inv_sqrt_5 = 1.0f / std::sqrt(5.0f);
    float inv_sqrt_9 = 1.0f / 3.0f;

    // 1. Embedding + embed_norm
    stage(ProfCtx::EMBED);
    encode_embed_norm(enc, buf_token_ids_, buf_x_, M);
    barrier();

    int n_closed = 0;
    int entry_n_closed = 0;
    int msg_bank_count = 0;

    // 2. Run every visit in visit_order_.
    for (size_t visit = 0; visit < visit_order_.size(); ++visit) {
        int lidx = visit_order_[visit];
        const LayerWeights& lw = layers_[lidx];
        const VisitState& vs = visit_states_[visit];

        // Loop pass boundary. The copies in each group are independent, so one barrier follows the group.
        stage(ProfCtx::ATTN_RES_CTRL);
        if (lidx == core_start_) {
            if (static_cast<int>(visit) == core_start_) {
                encode_copy(enc, buf_x_, 0, buf_entry_x_, 0, MD);
                entry_n_closed = n_closed;
                for (int b = 0; b < n_closed; ++b) {
                    encode_copy(enc, buf_closed_, b * closed_stride_bytes,
                                buf_entry_closed_, b * closed_stride_bytes, MD);
                }
                msg_bank_count = 0;
                barrier();
            } else {
                msg_bank_count = 0;
                for (int b = entry_n_closed + 1; b < n_closed; ++b) {
                    encode_copy(enc, buf_closed_, b * closed_stride_bytes,
                                buf_msg_bank_, msg_bank_count * closed_stride_bytes, MD);
                    ++msg_bank_count;
                }
                encode_copy(enc, buf_x_, 0, buf_msg_bank_, msg_bank_count * closed_stride_bytes, MD);
                ++msg_bank_count;
                barrier();

                encode_copy(enc, buf_entry_x_, 0, buf_x_, 0, MD);
                n_closed = entry_n_closed;
                for (int b = 0; b < entry_n_closed; ++b) {
                    encode_copy(enc, buf_entry_closed_, b * closed_stride_bytes,
                                buf_closed_, b * closed_stride_bytes, MD);
                }
                barrier();
            }
        }

        // Capture the hidden state before this visit for the MTP drafter (target_layer_ids, default [5, 23, 41, 48]).
        if (capture_mtp) {
            for (int c = 0; c < 4; ++c) {
                if (static_cast<int>(visit) == target_capture_ids_[c]) {
                    encode_copy(enc, buf_x_, 0, buf_mtp_cap_[c], 0, MD);
                }
            }
        }

        // Cross-pass message retrieval into buf_msg_out_. It can run concurrently with the attn_res dispatch below.
        bool has_messages = (lidx >= core_start_ && lidx < core_end_ && msg_bank_count > 0);
        if (has_messages) {
            AttnResParams mp{M, D, static_cast<uint32_t>(msg_bank_count), 0u, 4u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_msg_bank_, buf_x_, msg_queries_buf_[lidx - core_start_], buf_msg_out_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Attention input through the block attention residual. A sliding layer without messages uses the kernel
        // variant that also applies the norm.
        bool shared_qkv_in = false;
        if (lidx == 0) {
            if (has_messages) {
                // core_start_ == 0, pass 1 or later: wait for buf_msg_out_, then run the controllers on buf_x_.
                barrier();
                id x_bufs[3] = {buf_x_, buf_x_, buf_x_};
                size_t x_offs[3] = {0, 0, 0};
                size_t msg_offs[3] = {0, 1 * MD_bytes, 2 * MD_bytes};
                id dst_bufs[3] = {buf_q_in_, buf_k_in_, buf_v_in_};
                const TensorView* norms[3] = {
                    lw.is_sliding ? &lw.attn_norm : &lw.q_input_norm,
                    lw.is_sliding ? &lw.attn_norm : &lw.k_input_norm,
                    lw.is_sliding ? &lw.attn_norm : &lw.v_input_norm
                };
                int cidx[3] = {0, 1, 2};
                encode_ctrl_norm_group(enc, lw, 3, x_bufs, x_offs, msg_offs, norms, dst_bufs, cidx, M);
            } else if (lw.is_sliding) {
                encode_rmsnorm(enc, buf_x_, 0, lw.attn_norm, buf_q_in_, 0, M);
                shared_qkv_in = true;
                barrier();
            } else {
                encode_rmsnorm(enc, buf_x_, 0, lw.q_input_norm, buf_q_in_, 0, M);
                encode_rmsnorm(enc, buf_x_, 0, lw.k_input_norm, buf_k_in_, 0, M);
                encode_rmsnorm(enc, buf_x_, 0, lw.v_input_norm, buf_v_in_, 0, M);
                barrier();
            }
        } else if (lw.is_sliding && !has_messages) {
            AttnResParams ap{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_x_, lw.attn_query, buf_q_in_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.attn_norm.buffer offset:lw.attn_norm.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            shared_qkv_in = true;
            barrier();
        } else {
            uint32_t n_q = lw.is_sliding ? 1u : 3u;
            AttnResParams ap{M, D, static_cast<uint32_t>(n_closed), 1u, n_q, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_closed_, buf_x_, lw.attn_query, buf_read_out_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            size_t src_off[3] = {
                0,
                lw.is_sliding ? 0 : (1 * MD_bytes),
                lw.is_sliding ? 0 : (2 * MD_bytes)
            };
            id dst_bufs[3] = {buf_q_in_, buf_k_in_, buf_v_in_};
            const TensorView* norms[3] = {
                lw.is_sliding ? &lw.attn_norm : &lw.q_input_norm,
                lw.is_sliding ? &lw.attn_norm : &lw.k_input_norm,
                lw.is_sliding ? &lw.attn_norm : &lw.v_input_norm
            };
            if (has_messages) {
                id x_bufs[3] = {buf_read_out_, buf_read_out_, buf_read_out_};
                size_t msg_offs[3] = {0, 1 * MD_bytes, 2 * MD_bytes};
                int cidx[3] = {0, 1, 2};
                encode_ctrl_norm_group(enc, lw, 3, x_bufs, src_off, msg_offs, norms, dst_bufs, cidx, M);
            } else {
                // Global layer without messages: the three RMSNorms can run concurrently.
                for (int s = 0; s < 3; ++s) {
                    encode_rmsnorm(enc, buf_read_out_, src_off[s], *norms[s], dst_bufs[s], 0, M);
                }
                barrier();
            }
        }

        id k_in_buf = shared_qkv_in ? buf_q_in_ : buf_k_in_;
        id v_in_buf = shared_qkv_in ? buf_q_in_ : buf_v_in_;

        // Attention input projections. At M == 1 on oMLX checkpoints, fuse contiguous projections sharing the same
        // input into zero-copy slices of buf_in_proj_tmp_ to eliminate tiny under-occupied GEMVs (sink, wr, dyn_w).
        stage(ProfCtx::ATTN_PROJ_IN);
        const uint32_t q_dim  = static_cast<uint32_t>(num_heads_ * head_dim_);
        const uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
        const uint32_t r_dim  = static_cast<uint32_t>(num_heads_ * d_rel_);
        id q_lin_buf = buf_q_lin_, k_lin_buf = buf_k_lin_, v_lin_buf = buf_v_lin_;
        id r_lin_buf = buf_r_lin_, gate_buf  = buf_gate_,  sink_buf  = buf_sink_;
        id dyn_w_k_buf = buf_dyn_w_k_, dyn_w_v_buf = buf_dyn_w_v_;
        size_t q_lin_off = 0, k_lin_off = 0, v_lin_off = 0, r_lin_off = 0;
        size_t gate_off  = 0, sink_off  = 0, dyn_w_k_off = 0, dyn_w_v_off = 0;

        if (M == 1u && lw.has_fused_in_proj) {
            if (lw.is_sliding && shared_qkv_in) {
                encode_linear(enc, lw.in_proj_all, buf_q_in_, 0, buf_in_proj_tmp_, 0, 1u);
                q_lin_buf = buf_in_proj_tmp_; q_lin_off = 0;
                k_lin_buf = buf_in_proj_tmp_; k_lin_off = static_cast<size_t>(q_dim) * sizeof(float);
                v_lin_buf = buf_in_proj_tmp_; v_lin_off = static_cast<size_t>(q_dim + kv_dim) * sizeof(float);
                r_lin_buf = buf_in_proj_tmp_; r_lin_off = static_cast<size_t>(q_dim + 2u * kv_dim) * sizeof(float);
                gate_buf  = buf_in_proj_tmp_; gate_off  = static_cast<size_t>(q_dim + 2u * kv_dim + r_dim) * sizeof(float);
                sink_buf  = buf_in_proj_tmp_; sink_off  = static_cast<size_t>(2u * q_dim + 2u * kv_dim + r_dim) * sizeof(float);
            } else if (lw.is_sliding) {
                encode_linear(enc, lw.wq_du, buf_q_in_, 0, buf_q_lin_, 0, 1u);
                encode_linear(enc, lw.wk_dv, k_in_buf,  0, buf_k_lin_, 0, 1u);
                encode_linear(enc, lw.wv_dv, v_in_buf,  0, buf_v_lin_, 0, 1u);
                encode_linear(enc, lw.w_rgs, buf_q_in_, 0, buf_in_proj_tmp_, 0, 1u);
                r_lin_buf = buf_in_proj_tmp_; r_lin_off = 0;
                gate_buf  = buf_in_proj_tmp_; gate_off  = static_cast<size_t>(r_dim) * sizeof(float);
                sink_buf  = buf_in_proj_tmp_; sink_off  = static_cast<size_t>(r_dim + q_dim) * sizeof(float);
            } else {
                const size_t q_bytes = ((static_cast<size_t>(lw.q_proj_all.out_dim) * sizeof(float) + 255u) & ~size_t(255u));
                const size_t k_bytes = ((static_cast<size_t>(lw.k_proj_all.out_dim) * sizeof(float) + 255u) & ~size_t(255u));
                const size_t k_base = q_bytes;
                const size_t v_base = q_bytes + k_bytes;
                encode_linear(enc, lw.q_proj_all, buf_q_in_, 0, buf_in_proj_tmp_, 0,      1u);
                encode_linear(enc, lw.k_proj_all, k_in_buf,  0, buf_in_proj_tmp_, k_base, 1u);
                encode_linear(enc, lw.v_proj_all, v_in_buf,  0, buf_in_proj_tmp_, v_base, 1u);
                q_lin_buf   = buf_in_proj_tmp_; q_lin_off   = 0;
                r_lin_buf   = buf_in_proj_tmp_; r_lin_off   = static_cast<size_t>(q_dim) * sizeof(float);
                gate_buf    = buf_in_proj_tmp_; gate_off    = static_cast<size_t>(q_dim + r_dim) * sizeof(float);
                sink_buf    = buf_in_proj_tmp_; sink_off    = static_cast<size_t>(2u * q_dim + r_dim) * sizeof(float);
                k_lin_buf   = buf_in_proj_tmp_; k_lin_off   = k_base;
                dyn_w_k_buf = buf_in_proj_tmp_; dyn_w_k_off = k_base + static_cast<size_t>(kv_dim) * sizeof(float);
                v_lin_buf   = buf_in_proj_tmp_; v_lin_off   = v_base;
                dyn_w_v_buf = buf_in_proj_tmp_; dyn_w_v_off = v_base + static_cast<size_t>(kv_dim) * sizeof(float);
            }
        } else {
            id q_f16 = nil, k_f16 = nil, v_f16 = nil;
            if (M > 8u) {
                encode_f32_to_f16(enc, buf_q_in_, 0, buf_m4_q_f16_, 0, MD);
                q_f16 = buf_m4_q_f16_;
                if (shared_qkv_in) {
                    k_f16 = buf_m4_q_f16_;
                    v_f16 = buf_m4_q_f16_;
                } else {
                    encode_f32_to_f16(enc, k_in_buf, 0, buf_m4_k_f16_, 0, MD);
                    encode_f32_to_f16(enc, v_in_buf, 0, buf_m4_v_f16_, 0, MD);
                    k_f16 = buf_m4_k_f16_;
                    v_f16 = buf_m4_v_f16_;
                }
                barrier();
            }
            encode_linear(enc, lw.wq_du,     buf_q_in_, 0, buf_q_lin_, 0, M, false, q_f16);
            encode_linear(enc, lw.wr_du,     buf_q_in_, 0, buf_r_lin_, 0, M, false, q_f16);
            encode_linear(enc, lw.sink_proj, buf_q_in_, 0, buf_sink_,  0, M, false, q_f16);
            encode_linear(enc, lw.gate_attn, buf_q_in_, 0, buf_gate_,  0, M, false, q_f16);
            encode_linear(enc, lw.wk_dv,     k_in_buf,  0, buf_k_lin_, 0, M, false, k_f16);
            encode_linear(enc, lw.wv_dv,     v_in_buf,  0, buf_v_lin_, 0, M, false, v_f16);
            if (!lw.is_sliding) {
                encode_linear(enc, lw.k_sconv_dyn_proj, k_in_buf, 0, buf_dyn_w_k_, 0, M, false, k_f16);
                encode_linear(enc, lw.v_sconv_dyn_proj, v_in_buf, 0, buf_dyn_w_v_, 0, M, false, v_f16);
            }
        }
        barrier();

        // The K/V short convs and the Q/rel head prep read separate inputs and can run concurrently.
        InkAttnParams ap{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(d_rel_), static_cast<uint32_t>(rel_extent_),
            lw.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            static_cast<uint32_t>(start_pos), static_cast<uint32_t>(start_pos + M_int),
            static_cast<uint32_t>(vs.kv_cap),
            qk_clip_, rel_clip_, log_alpha_, log_floor_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u
        };

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_q_rel_prep_];
        bind_buffers(enc, {{q_lin_buf, q_lin_off}, lw.q_scale, {r_lin_buf, r_lin_off}, lw.r_scale,
                           buf_q_ready_, buf_r_ready_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        stage(ProfCtx::SCONV_KV);
        const bool use_sconv_pf = (M >= 16u && !save_conv_tape);
        if (lw.is_sliding) {
            SconvParams sp{M, kv_dim, static_cast<uint32_t>(num_kv_heads_), 0u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            if (use_sconv_pf) {
                const uint32_t m_tiles = ceil_div(M, 8u);
                const MTLSize tg_pf = MTLSizeMake(std::min<uint32_t>(32u, kv_dim), std::min<uint32_t>(8u, m_tiles), 1);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_pf_];
                bind_buffers(enc, {{k_lin_buf, k_lin_off}, lw.k_sconv_w, vs.conv_k, buf_x_, buf_k_conv_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(kv_dim, m_tiles, 1) threadsPerThreadgroup:tg_pf];

                bind_buffers(enc, {{v_lin_buf, v_lin_off}, lw.v_sconv_w, vs.conv_v, buf_x_, buf_v_conv_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(kv_dim, m_tiles, 1) threadsPerThreadgroup:tg_pf];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
                bind_buffers(enc, {{k_lin_buf, k_lin_off}, lw.k_sconv_w, vs.conv_k, buf_x_, buf_k_conv_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_k : vs.conv_k) offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                bind_buffers(enc, {{v_lin_buf, v_lin_off}, lw.v_sconv_w, vs.conv_v, buf_x_, buf_v_conv_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_v : vs.conv_v) offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            SconvParams sp{M, kv_dim, static_cast<uint32_t>(num_kv_heads_), 0u, inv_sqrt_9, save_conv_tape ? 1u : 0u};
            if (use_sconv_pf) {
                const uint32_t m_tiles = ceil_div(M, 8u);
                const MTLSize tg_pf = MTLSizeMake(std::min<uint32_t>(32u, kv_dim), std::min<uint32_t>(8u, m_tiles), 1);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_dy_pf_];
                bind_buffers(enc, {{k_lin_buf, k_lin_off}, lw.k_sconv_w, vs.conv_k});
                [enc setBuffer:(id<MTLBuffer>)buf_k_conv_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)dyn_w_k_buf offset:dyn_w_k_off atIndex:6];
                [enc dispatchThreads:MTLSizeMake(kv_dim, m_tiles, 1) threadsPerThreadgroup:tg_pf];

                bind_buffers(enc, {{v_lin_buf, v_lin_off}, lw.v_sconv_w, vs.conv_v});
                [enc setBuffer:(id<MTLBuffer>)buf_v_conv_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)dyn_w_v_buf offset:dyn_w_v_off atIndex:6];
                [enc dispatchThreads:MTLSizeMake(kv_dim, m_tiles, 1) threadsPerThreadgroup:tg_pf];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_dy_];
                bind_buffers(enc, {{k_lin_buf, k_lin_off}, lw.k_sconv_w, vs.conv_k});
                [enc setBuffer:(id<MTLBuffer>)buf_k_conv_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_k : vs.conv_k) offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)dyn_w_k_buf offset:dyn_w_k_off atIndex:7];
                [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                bind_buffers(enc, {{v_lin_buf, v_lin_off}, lw.v_sconv_w, vs.conv_v});
                [enc setBuffer:(id<MTLBuffer>)buf_v_conv_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_v : vs.conv_v) offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)dyn_w_v_buf offset:dyn_w_v_off atIndex:7];
                [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        barrier();

        // KV prep, relative bias profiles, and (in prefill) conv_state tail copy run concurrently.
        {
            stage(ProfCtx::QKV_PREP_REL);
            if (use_sconv_pf) {
                const size_t tail_off = static_cast<size_t>(M - 3u) * kv_dim * sizeof(float);
                encode_copy(enc, k_lin_buf, k_lin_off + tail_off, vs.conv_k, 0, 3u * kv_dim);
                encode_copy(enc, v_lin_buf, v_lin_off + tail_off, vs.conv_v, 0, 3u * kv_dim);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_kv_prep_];
            bind_buffers(enc, {buf_k_conv_, buf_v_conv_, vs.k_cache, vs.v_cache});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            const uint32_t active_dist = std::min<uint32_t>(rel_extent_, ap.kv_len);
            if (M >= 4u && d_rel_ == 16) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_rel_prof_tiled_];
                bind_buffers(enc, {buf_r_ready_, lw.rel_basis, buf_profiles_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(active_dist, 64u), ceil_div(M * num_heads_, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (num_heads_ <= 32 && d_rel_ == 16) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_rel_prof_m1_];
                bind_buffers(enc, {buf_r_ready_, lw.rel_basis, buf_profiles_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(active_dist, 64u), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_rel_prof_];
                bind_buffers(enc, {buf_r_ready_, lw.rel_basis, buf_profiles_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(active_dist, num_heads_, M)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(64u, active_dist), 4, 1)];
            }
            barrier();

            // High-occupancy GQA attention: Split-K FlashDecoding for M=1, FlashAttention MMA (+ Split-K) for M >= 2.
            stage(ProfCtx::ATTN_CORE);
            const uint32_t gqa = static_cast<uint32_t>(num_heads_ / num_kv_heads_);
            const uint32_t kv_active = lw.is_sliding
                ? std::min<uint32_t>(ap.kv_len, static_cast<uint32_t>(sliding_window_))
                : ap.kv_len;

            if (M == 1u && gqa <= 4u) {
                const uint32_t ns = (kv_active <= 192u) ? 1u : std::min<uint32_t>(32u, ceil_div(kv_active, 64u));
                ap.num_splits = ns;
                id out_dst = (ns == 1u) ? buf_attn_out_ : buf_attn_part_o_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_splitk_];
                bind_buffers(enc, {buf_q_ready_, buf_profiles_, {sink_buf, sink_off}, {gate_buf, gate_off},
                                   vs.k_cache, vs.v_cache, out_dst, buf_attn_part_lse_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, ns)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (ns > 1u) {
                    barrier();
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_combine_];
                    bind_buffers(enc, {buf_attn_part_o_, buf_attn_part_lse_, {sink_buf, sink_off},
                                       {gate_buf, gate_off}, buf_attn_out_});
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(num_heads_, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            } else if (M >= 2u) {
                const uint32_t ns = (M <= 16u && kv_active > 192u)
                    ? std::min<uint32_t>(32u, ceil_div(kv_active, 128u))
                    : 1u;
                ap.num_splits = ns;
                id out_dst = (ns == 1u) ? buf_attn_out_ : buf_attn_part_o_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_flash_attn_];
                bind_buffers(enc, {buf_q_ready_, buf_profiles_, {sink_buf, sink_off}, {gate_buf, gate_off},
                                   vs.k_cache, vs.v_cache, out_dst, buf_attn_part_lse_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M * gqa, 32u), num_kv_heads_, ns)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (ns > 1u) {
                    barrier();
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_combine_];
                    bind_buffers(enc, {buf_attn_part_o_, buf_attn_part_lse_, {sink_buf, sink_off},
                                       {gate_buf, gate_off}, buf_attn_out_});
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(num_heads_, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_];
                bind_buffers(enc, {buf_q_ready_, buf_profiles_, {sink_buf, sink_off}, {gate_buf, gate_off},
                                   vs.k_cache, vs.v_cache, buf_attn_out_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        }

        stage(ProfCtx::ATTN_PROJ_OUT);
        id wo_f16 = nil;
        if (M > 8u) {
            encode_f32_to_f16(enc, buf_attn_out_, 0, buf_m4_q_f16_, 0, M * static_cast<uint32_t>(num_heads_ * head_dim_));
            wo_f16 = buf_m4_q_f16_;
            barrier();
        }
        encode_linear(enc, lw.wo_ud, buf_attn_out_, 0, buf_proj_out_, 0, M, false, wo_f16);
        barrier();

        // Post-attention short conv and, on a block boundary, the copy of x into buf_closed_. The two are independent.
        {
            SconvParams sp{M, D, 1u, lw.is_boundary ? 0u : 1u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            if (use_sconv_pf) {
                const uint32_t m_tiles = ceil_div(M, 8u);
                const MTLSize tg_pf = MTLSizeMake(std::min<uint32_t>(32u, D), std::min<uint32_t>(8u, m_tiles), 1);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_pf_];
                bind_buffers(enc, {buf_proj_out_, lw.attn_sconv_w, vs.conv_attn, buf_x_, buf_residual_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D, m_tiles, 1) threadsPerThreadgroup:tg_pf];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
                bind_buffers(enc, {buf_proj_out_, lw.attn_sconv_w, vs.conv_attn, buf_x_, buf_residual_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_attn : vs.conv_attn) offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (lw.is_boundary) {
                encode_copy(enc, buf_x_, 0, buf_closed_, n_closed * closed_stride_bytes, MD);
                ++n_closed;
            }
            barrier();
        }

        // MLP input through the block attention residual, with the norm in the same kernel when there are no messages.
        stage(ProfCtx::MLP_IN_CTRL);
        if (use_sconv_pf) {
            encode_copy(enc, buf_proj_out_, static_cast<size_t>(M - 3u) * D * sizeof(float), vs.conv_attn, 0, 3u * D);
        }
        if (!has_messages) {
            AttnResParams mp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_residual_, lw.mlp_query, buf_ffn_in_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.mlp_norm.buffer offset:lw.mlp_norm.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        } else {
            AttnResParams mp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_closed_, buf_residual_, lw.mlp_query, buf_read_out_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            id x_bufs[3] = {buf_read_out_, nil, nil};
            size_t x_offs[3] = {0, 0, 0};
            size_t msg_offs[3] = {3 * MD_bytes, 0, 0};
            const TensorView* norms[3] = {&lw.mlp_norm, nullptr, nullptr};
            id dst_bufs[3] = {buf_ffn_in_, nil, nil};
            int cidx[3] = {3, 0, 0};
            encode_ctrl_norm_group(enc, lw, 1, x_bufs, x_offs, msg_offs, norms, dst_bufs, cidx, M);
        }

        // Sparse MoE. Independent per-projection formats (NVFP4 / MXFP8 / MLX dynamic affine).
        // The router matmul and optional w13 activation quant / FP16 cast run concurrently.
        {
            stage(ProfCtx::MOE_ROUTER_SORT);
            const bool use_grouped_moe = (M >= 4u);
            const bool use_worklist    = (M >= 16u);
            const bool use_moe_f16_pipe = (use_worklist &&
                                           lw.w13.fmt == ExpertFmt::MLX_AFFINE &&
                                           lw.w2.fmt == ExpertFmt::MLX_AFFINE);

            if (M <= 8u && (D & 3u) == 0u) {
                size_t rw_off = lw.router_w.offset;
                uint32_t rw_ac = 0u;
                resolve_aligned4(lw.router_w, D * (lw.router_w_f32 ? 4u : 2u), rw_off, rw_ac);
                QmmParams rp_q{M, static_cast<uint32_t>(num_experts_), D, rw_ac << 1u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.router_w_f32 ? pso_ink_router_gemv_f32_ : pso_ink_router_gemv_bf16_)];
                bind_buffers(enc, {{lw.router_w.buffer, rw_off}, {buf_ffn_in_, 0}, {buf_router_logits_, 0}});
                [enc setBytes:&rp_q length:sizeof(rp_q) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(num_experts_), 4u), ceil_div(M, 4u), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                encode_dense_mat(enc, lw.router_w, lw.router_w_f32, static_cast<uint32_t>(num_experts_), D,
                                 buf_ffn_in_, 0, buf_router_logits_, 0, M);
            }

            id w13_x_buf = buf_ffn_in_;
            if (use_moe_f16_pipe) {
                encode_f32_to_f16(enc, buf_ffn_in_, 0, buf_ffn_f16_, 0, MD);
                w13_x_buf = buf_ffn_f16_;
            } else if (exact_nvfp4_act_ && lw.w13.fmt != ExpertFmt::MLX_AFFINE) {
                ActQuantParams aq{M, D};
                if (lw.w13.fmt == ExpertFmt::MXFP8) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_mxfp8_act_q_];
                    bind_buffers(enc, {buf_ffn_in_, buf_ffn_q_});
                    [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_act_q_];
                    bind_buffers(enc, {buf_ffn_in_, buf_ffn_q_});
                    [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_outer_ offset:0 atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                w13_x_buf = buf_ffn_q_;
            }
            barrier();

            RouterParams rp{M, D, static_cast<uint32_t>(num_experts_), static_cast<uint32_t>(top_k_), route_scale_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_router_sel_];
            bind_buffers(enc, {buf_router_logits_, lw.router_bias, buf_top_idx_, buf_top_w_});
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M, 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            MoeNvfp4Params mp{M, D, static_cast<uint32_t>(moe_inter_), static_cast<uint32_t>(top_k_),
                              gate_softcap_, up_softcap_, exact_nvfp4_act_ ? 1u : 0u};
            if (use_grouped_moe) {
                const uint32_t total_slots = M * static_cast<uint32_t>(top_k_);
                const uint32_t max_items = std::min<uint32_t>(
                    total_slots, total_slots / 32u + static_cast<uint32_t>(num_experts_));
                MoeGroupParams gp{total_slots, static_cast<uint32_t>(num_experts_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_sort_items_];
                bind_buffers(enc, {buf_top_idx_, buf_moe_exp_cnt_, buf_moe_exp_off_, buf_moe_sorted_,
                                   buf_moe_items_, buf_moe_n_items_});
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                barrier();

                // Stage 1: W13 + softcapped SwiGLU (grouped)
                stage(ProfCtx::MOE_W13);
                if (lw.w13.fmt == ExpertFmt::MLX_AFFINE) {
                    const uint32_t qs = lw.w13.qspec.scheme_code();
                    const bool a16 = lw.w13.is_aligned16(D);
                    const TensorView& sv = lw.w13.qspec.is_unquantized() ? lw.w13.w : lw.w13.s;
                    const TensorView& bv = lw.w13.qspec.is_unquantized() ? lw.w13.w : lw.w13.b;
                    size_t w13_off = lw.w13.w.offset;
                    uint32_t w13_ac = 0u;
                    resolve_aligned4(lw.w13.w, static_cast<uint32_t>(lw.w13.qspec.row_bytes(D)), w13_off, w13_ac);
                    MoeNvfp4Params mp_w13 = mp;
                    mp_w13.use_act_quant = (mp.use_act_quant & 1u) | (w13_ac << 1u);
                    if (use_moe_f16_pipe) {
                        uint32_t gx = 0u;
                        if (metal4_nax_active_) {
                            id pso = get_m4_moe_pso(pso_m4_moe_w13_wl_cache_, "m4_ink_moe_w13_dyn_wl", qs, a16);
                            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                            gx = ceil_div(2u * static_cast<uint32_t>(moe_inter_), 64u);
                        } else {
                            id pso = get_dyn_pso(pso_dyn_moe_w13_grp128_cache_, "inkling_moe_w13_dyn_grp128_f16", qs, a16);
                            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                            gx = ceil_div(2u * static_cast<uint32_t>(moe_inter_), 128u);
                        }
                        bind_buffers(enc, {{lw.w13.w.buffer, w13_off}, sv, bv, w13_x_buf, buf_moe_sorted_, buf_moe_items_,
                                           buf_moe_n_items_, buf_moe_mid_});
                        [enc setBytes:&mp_w13 length:sizeof(mp_w13) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(gx, max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_worklist) {
                        id pso = get_dyn_pso(pso_dyn_moe_w13_grp32_cache_, "inkling_moe_w13_dyn_grp32", qs, a16);
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                        bind_buffers(enc, {{lw.w13.w.buffer, w13_off}, sv, bv, w13_x_buf, buf_moe_sorted_, buf_moe_items_,
                                           buf_moe_n_items_, buf_moe_mid_});
                        [enc setBytes:&mp_w13 length:sizeof(mp_w13) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * static_cast<uint32_t>(moe_inter_), 64u), max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id pso = get_dyn_pso(pso_dyn_moe_w13_grp_gemv_cache_, "inkling_moe_w13_dyn_grp_gemv", qs, a16);
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                        bind_buffers(enc, {{lw.w13.w.buffer, w13_off}, sv, bv, w13_x_buf, buf_moe_sorted_, buf_moe_items_,
                                           buf_moe_n_items_, buf_moe_mid_});
                        [enc setBytes:&mp_w13 length:sizeof(mp_w13) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(moe_inter_, 16u), max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                } else if (lw.w13.fmt == ExpertFmt::MXFP8) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_mxfp8_w13_grp_];
                    bind_buffers(enc, {lw.w13.w, lw.w13.s, w13_x_buf, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                       buf_moe_sorted_, buf_moe_mid_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * moe_inter_, 32u), num_experts_, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_w13_grp_];
                    bind_buffers(enc, {lw.w13.w, lw.w13.s, w13_x_buf, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                       buf_moe_sorted_, buf_moe_mid_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    bind_buffers(enc, {lw.w13.amax, lw.w13.denom, buf_ffn_outer_}, 8);
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * moe_inter_, 32u), num_experts_, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                // Optional intermediate activation quantization for W2
                id w2_mid_buf = buf_moe_mid_;
                if (exact_nvfp4_act_ && lw.w2.fmt != ExpertFmt::MLX_AFFINE) {
                    ActQuantParams aq{M * static_cast<uint32_t>(top_k_), static_cast<uint32_t>(moe_inter_)};
                    if (lw.w2.fmt == ExpertFmt::MXFP8) {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_mxfp8_act_q_];
                        bind_buffers(enc, {buf_moe_mid_, buf_moe_mid_q_});
                        [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                    } else {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_act_q_];
                        bind_buffers(enc, {buf_moe_mid_, buf_moe_mid_q_});
                        [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_mid_outer_ offset:0 atIndex:3];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(M * top_k_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    w2_mid_buf = buf_moe_mid_q_;
                }

                // Stage 2: W2 (grouped)
                stage(ProfCtx::MOE_W2_RED);
                if (lw.w2.fmt == ExpertFmt::MLX_AFFINE) {
                    const uint32_t qs = lw.w2.qspec.scheme_code();
                    const bool a16 = lw.w2.is_aligned16(static_cast<uint32_t>(moe_inter_));
                    const TensorView& sv = lw.w2.qspec.is_unquantized() ? lw.w2.w : lw.w2.s;
                    const TensorView& bv = lw.w2.qspec.is_unquantized() ? lw.w2.w : lw.w2.b;
                    size_t w2_off = lw.w2.w.offset;
                    uint32_t w2_ac = 0u;
                    resolve_aligned4(lw.w2.w, static_cast<uint32_t>(lw.w2.qspec.row_bytes(static_cast<uint32_t>(moe_inter_))), w2_off, w2_ac);
                    MoeNvfp4Params mp_w2 = mp;
                    mp_w2.use_act_quant = (mp.use_act_quant & 1u) | (w2_ac << 1u);
                    if (use_moe_f16_pipe) {
                        uint32_t gx = 0u;
                        if (metal4_nax_active_) {
                            id pso = get_m4_moe_pso(pso_m4_moe_w2_wl_cache_, "m4_ink_moe_w2_dyn_wl", qs, a16);
                            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                            gx = ceil_div(D, 64u);
                        } else {
                            id pso = get_dyn_pso(pso_dyn_moe_w2_grp128_cache_, "inkling_moe_w2_dyn_grp128_f16", qs, a16);
                            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                            gx = ceil_div(D, 128u);
                        }
                        bind_buffers(enc, {{lw.w2.w.buffer, w2_off}, sv, bv, w2_mid_buf, buf_top_w_, buf_moe_sorted_,
                                           buf_moe_items_, buf_moe_n_items_, buf_moe_slot_out_});
                        [enc setBytes:&mp_w2 length:sizeof(mp_w2) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(gx, max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_worklist) {
                        id pso = get_dyn_pso(pso_dyn_moe_w2_grp32_cache_, "inkling_moe_w2_dyn_grp32", qs, a16);
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                        bind_buffers(enc, {{lw.w2.w.buffer, w2_off}, sv, bv, w2_mid_buf, buf_top_w_, buf_moe_sorted_,
                                           buf_moe_items_, buf_moe_n_items_, buf_moe_slot_out_});
                        [enc setBytes:&mp_w2 length:sizeof(mp_w2) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 64u), max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id pso = get_dyn_pso(pso_dyn_moe_w2_grp_gemv_cache_, "inkling_moe_w2_dyn_grp_gemv", qs, a16);
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                        bind_buffers(enc, {{lw.w2.w.buffer, w2_off}, sv, bv, w2_mid_buf, buf_top_w_, buf_moe_sorted_,
                                           buf_moe_items_, buf_moe_n_items_, buf_moe_slot_out_});
                        [enc setBytes:&mp_w2 length:sizeof(mp_w2) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 16u), max_items, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                } else if (lw.w2.fmt == ExpertFmt::MXFP8) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_mxfp8_w2_grp_];
                    bind_buffers(enc, {lw.w2.w, lw.w2.s, w2_mid_buf, buf_top_w_, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                       buf_moe_sorted_, buf_moe_slot_out_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), num_experts_, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_w2_grp_];
                    bind_buffers(enc, {lw.w2.w, lw.w2.s, w2_mid_buf, buf_top_w_, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                       buf_moe_sorted_, buf_moe_slot_out_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    bind_buffers(enc, {lw.w2.amax, lw.w2.denom, buf_moe_mid_outer_}, 9);
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), num_experts_, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                if (use_moe_f16_pipe) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_reduce_f16_];
                    bind_buffers(enc, {buf_moe_slot_out_, buf_moe_out_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ceil_div(D, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_reduce_v4_];
                    bind_buffers(enc, {buf_moe_slot_out_, buf_moe_out_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ceil_div(D, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();
            } else {
                // Stage 1: W13 + softcapped SwiGLU (decode M < 4)
                stage(ProfCtx::MOE_W13);
                if (lw.w13.fmt == ExpertFmt::MLX_AFFINE) {
                    const uint32_t qs = lw.w13.qspec.scheme_code();
                    const bool a16 = lw.w13.is_aligned16(D);
                    const TensorView& sv = lw.w13.qspec.is_unquantized() ? lw.w13.w : lw.w13.s;
                    const TensorView& bv = lw.w13.qspec.is_unquantized() ? lw.w13.w : lw.w13.b;
                    size_t w13_off = lw.w13.w.offset;
                    uint32_t w13_ac = 0u;
                    resolve_aligned4(lw.w13.w, static_cast<uint32_t>(lw.w13.qspec.row_bytes(D)), w13_off, w13_ac);
                    MoeNvfp4Params mp_w13 = mp;
                    mp_w13.use_act_quant = (mp.use_act_quant & 1u) | (w13_ac << 1u);
                    id pso = get_dyn_pso(pso_dyn_moe_w13_cache_, "inkling_moe_w13_dyn", qs, a16);
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                    bind_buffers(enc, {{lw.w13.w.buffer, w13_off}, sv, bv, w13_x_buf, buf_top_idx_, buf_moe_mid_});
                    [enc setBytes:&mp_w13 length:sizeof(mp_w13) atIndex:6];
                } else if (lw.w13.fmt == ExpertFmt::MXFP8) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_mxfp8_w13_];
                    bind_buffers(enc, {lw.w13.w, lw.w13.s, w13_x_buf, buf_top_idx_, buf_moe_mid_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_w13_];
                    bind_buffers(enc, {lw.w13.w, lw.w13.s, w13_x_buf, buf_top_idx_, buf_moe_mid_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    bind_buffers(enc, {lw.w13.amax, lw.w13.denom, buf_ffn_outer_}, 6);
                }
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(moe_inter_, 16u), M * top_k_, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                id w2_mid_buf = buf_moe_mid_;
                if (exact_nvfp4_act_ && lw.w2.fmt != ExpertFmt::MLX_AFFINE) {
                    ActQuantParams aq{M * static_cast<uint32_t>(top_k_), static_cast<uint32_t>(moe_inter_)};
                    if (lw.w2.fmt == ExpertFmt::MXFP8) {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_mxfp8_act_q_];
                        bind_buffers(enc, {buf_moe_mid_, buf_moe_mid_q_});
                        [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                    } else {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_act_q_];
                        bind_buffers(enc, {buf_moe_mid_, buf_moe_mid_q_});
                        [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_mid_outer_ offset:0 atIndex:3];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(M * top_k_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    w2_mid_buf = buf_moe_mid_q_;
                }

                // Stage 2: W2 + combine (decode M < 4)
                stage(ProfCtx::MOE_W2_RED);
                if (lw.w2.fmt == ExpertFmt::MLX_AFFINE) {
                    const uint32_t qs = lw.w2.qspec.scheme_code();
                    const bool a16 = lw.w2.is_aligned16(static_cast<uint32_t>(moe_inter_));
                    const TensorView& sv = lw.w2.qspec.is_unquantized() ? lw.w2.w : lw.w2.s;
                    const TensorView& bv = lw.w2.qspec.is_unquantized() ? lw.w2.w : lw.w2.b;
                    size_t w2_off = lw.w2.w.offset;
                    uint32_t w2_ac = 0u;
                    resolve_aligned4(lw.w2.w, static_cast<uint32_t>(lw.w2.qspec.row_bytes(static_cast<uint32_t>(moe_inter_))), w2_off, w2_ac);
                    MoeNvfp4Params mp_w2 = mp;
                    mp_w2.use_act_quant = (mp.use_act_quant & 1u) | (w2_ac << 1u);
                    id pso = get_dyn_pso(pso_dyn_moe_w2_slot_cache_, "inkling_moe_w2_dyn_slot", qs, a16);
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                    bind_buffers(enc, {{lw.w2.w.buffer, w2_off}, sv, bv, w2_mid_buf, buf_top_idx_, buf_top_w_, buf_moe_slot_out_});
                    [enc setBytes:&mp_w2 length:sizeof(mp_w2) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 16u), M * top_k_, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    barrier();

                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_reduce_v4_];
                    bind_buffers(enc, {buf_moe_slot_out_, buf_moe_out_});
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ceil_div(D, 4u), M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrier();
                } else {
                    if (lw.w2.fmt == ExpertFmt::MXFP8) {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_mxfp8_w2_];
                        bind_buffers(enc, {lw.w2.w, lw.w2.s, w2_mid_buf, buf_top_idx_, buf_top_w_, buf_moe_out_});
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    } else {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_w2_];
                        bind_buffers(enc, {lw.w2.w, lw.w2.s, w2_mid_buf, buf_top_idx_, buf_top_w_, buf_moe_out_});
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        bind_buffers(enc, {lw.w2.amax, lw.w2.denom, buf_moe_mid_outer_}, 7);
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 16u), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    barrier();
                }
            }
        }

        // Post-MLP short conv plus the residual gives the new x.
        {
            SconvParams sp{M, D, 1u, 1u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            if (use_sconv_pf) {
                const uint32_t m_tiles = ceil_div(M, 8u);
                const MTLSize tg_pf = MTLSizeMake(std::min<uint32_t>(32u, D), std::min<uint32_t>(8u, m_tiles), 1);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_pf_];
                bind_buffers(enc, {buf_moe_out_, lw.mlp_sconv_w, vs.conv_mlp, buf_residual_, buf_x_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D, m_tiles, 1) threadsPerThreadgroup:tg_pf];
                barrier();
                encode_copy(enc, buf_moe_out_, static_cast<size_t>(M - 3u) * D * sizeof(float), vs.conv_mlp, 0, 3u * D);
                barrier();
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
                bind_buffers(enc, {buf_moe_out_, lw.mlp_sconv_w, vs.conv_mlp, buf_residual_, buf_x_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_mlp : vs.conv_mlp) offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        }
    }

    // 3. Final block attention residual and norm, optional MTP capture, unembed.
    if (compute_logits || capture_mtp) {
        stage(ProfCtx::LM_HEAD);
        {
            AttnResParams fp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_x_, output_query_, buf_read_out_});
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (capture_mtp) {
            bool copied_final = false;
            for (int c = 0; c < 4; ++c) {
                if (target_capture_ids_[c] == static_cast<int>(visit_order_.size())) {
                    encode_copy(enc, buf_read_out_, 0, buf_mtp_cap_[c], 0, MD);
                    copied_final = true;
                }
            }
            if (copied_final) barrier();
        }

        if (verify_all_logits) {
            LinearWeight unembed_unpadded = unembed_;
            unembed_unpadded.out_dim = static_cast<uint32_t>(unpadded_vocab_size_);
            encode_dyn_lmhead_argmax(enc, unembed_unpadded, buf_read_out_, 0, M, buf_argmax_out_, 0);
        } else if (compute_logits && skip_logits && compute_argmax) {
            size_t last_off = static_cast<size_t>(M - 1u) * D * sizeof(float);
            LinearWeight unembed_unpadded = unembed_;
            unembed_unpadded.out_dim = static_cast<uint32_t>(unpadded_vocab_size_);
            encode_dyn_lmhead_argmax(enc, unembed_unpadded, buf_read_out_, last_off, 1u, buf_argmax_out_, 0);
        } else if (compute_logits) {
            size_t last_off = static_cast<size_t>(M - 1u) * D * sizeof(float);
            LinearWeight unembed_unpadded = unembed_;
            unembed_unpadded.out_dim = static_cast<uint32_t>(unpadded_vocab_size_);
            encode_linear(enc, unembed_unpadded, buf_read_out_, last_off, buf_logits_, 0, 1u);
            barrier();

            if (logit_softcap_ > 0.0f) {
                SoftcapParams sc{static_cast<uint32_t>(unpadded_vocab_size_), logit_softcap_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_softcap_];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBytes:&sc length:sizeof(sc) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(unpadded_vocab_size_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            if (compute_argmax) {
                uint32_t V = static_cast<uint32_t>(unpadded_vocab_size_);
                uint32_t n_tg = 128u;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                bind_buffers(enc, {buf_logits_, buf_argmax_parts_});
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    }
}

void Inkling2Model::encode_mtp_observe(id enc_id, int M_int, int start_pos) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    uint32_t M = static_cast<uint32_t>(M_int);
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    for (int b = 0; b < mtp_num_layers_; ++b) {
        const DraftBlockWeights& bw = mtp_blocks_[b];
        const DraftBlockState& bs = mtp_states_[b];

        MtpMixParams mp{M, D, 0u, rms_eps_, mtp_blend_[b][0], mtp_blend_[b][1], mtp_blend_[b][2], mtp_blend_[b][3]};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_mix_norm_];
        bind_buffers(enc, {buf_mtp_cap_[0], buf_mtp_cap_[1], buf_mtp_cap_[2], buf_mtp_cap_[3], bw.dflare_norm,
                           buf_mtp_mix_});
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, bw.k_proj_ctx, kv_dim, D, buf_mtp_mix_, 0, buf_k_lin_, 0, M);
        encode_bf16_mat(enc, bw.v_proj_ctx, kv_dim, D, buf_mtp_mix_, 0, buf_v_lin_, 0, M);
        barrier();

        MtpAttnParams ap{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(start_pos),
            static_cast<uint32_t>(start_pos + M_int), static_cast<uint32_t>(bs.kv_cap),
            bs.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            rms_eps_, mtp_rope_theta_, attn_scale
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_k_rope_];
        bind_buffers(enc, {buf_k_lin_, buf_v_lin_, bw.k_norm_ctx, bs.k_cache, bs.v_cache});
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }

    // The Markov context uses only the last committed row (M - 1).
    MtpMixParams mmp{1u, D, M - 1u, rms_eps_, mtp_blend_[3][0], mtp_blend_[3][1], mtp_blend_[3][2], mtp_blend_[3][3]};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_mix_norm_];
    bind_buffers(enc, {buf_mtp_cap_[0], buf_mtp_cap_[1], buf_mtp_cap_[2], buf_mtp_cap_[3], mtp_markov_dflare_norm_,
                       buf_mtp_markov_ctx_});
    [enc setBytes:&mmp length:sizeof(mmp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
}

void Inkling2Model::encode_mtp_propose(id enc_id, int /*anchor_token*/, int count) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    uint32_t B = static_cast<uint32_t>(mtp_block_size_); // 8
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t q_dim = static_cast<uint32_t>(num_heads_ * head_dim_);
    uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    // 1. Row 0 = embed_norm(embed(anchor)) from buf_mtp_tok_ring_[0], rows 1..7 = mask_embed
    encode_embed_norm(enc, buf_mtp_tok_ring_, buf_mtp_h_, 1u);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_fill_masks_];
    bind_buffers(enc, {mtp_mask_embed_, buf_mtp_h_});
    [enc setBytes:&D length:sizeof(D) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, B - 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // 2. Draft blocks, bidirectional over the B rows.
    for (int b = 0; b < mtp_num_layers_; ++b) {
        const DraftBlockWeights& bw = mtp_blocks_[b];
        const DraftBlockState& bs = mtp_states_[b];

        // summed = (b==0) ? h : (h + res) -> buf_mtp_res_, normed -> buf_mtp_normed_
        MtpAddNormParams anp{B, D, (b > 0) ? 1u : 0u, 1u, rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_norm_];
        bind_buffers(enc, {buf_mtp_h_, buf_mtp_res_, bw.input_layernorm, buf_mtp_res_, buf_mtp_normed_});
        [enc setBytes:&anp length:sizeof(anp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // Q, K and V projections, which can run concurrently. With B <= 8 rows they take the inkling_qmm_bf16_m8 path.
        encode_bf16_mat(enc, bw.q_proj, q_dim, D, buf_mtp_normed_, 0, buf_q_lin_, 0, B);
        encode_bf16_mat(enc, bw.k_proj, kv_dim, D, buf_mtp_normed_, 0, buf_k_lin_, 0, B);
        encode_bf16_mat(enc, bw.v_proj, kv_dim, D, buf_mtp_normed_, 0, buf_v_lin_, 0, B);
        barrier();

        MtpAttnParams ap{
            B, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(mtp_pos_),
            static_cast<uint32_t>(mtp_pos_), static_cast<uint32_t>(bs.kv_cap),
            bs.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            rms_eps_, mtp_rope_theta_, attn_scale
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_qkv_prep_];
        bind_buffers(enc, {buf_q_lin_, buf_k_lin_, buf_v_lin_, bw.q_norm, bw.k_norm, buf_q_ready_, buf_mtp_k_self_,
                           buf_mtp_v_self_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads_ + num_kv_heads_, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        const uint32_t kv_active = bs.is_sliding
            ? std::min<uint32_t>(ap.ctx_len, static_cast<uint32_t>(sliding_window_))
            : ap.ctx_len;
        if ((num_heads_ / num_kv_heads_) == 3 && B <= 16u) {
            const uint32_t ns = (kv_active <= 128u) ? 1u : std::min<uint32_t>(32u, ceil_div(kv_active + B, 128u));
            id out_dst = (ns == 1u) ? buf_attn_out_ : buf_attn_part_o_;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_attn_splitk_];
            bind_buffers(enc, {buf_q_ready_, bs.k_cache, bs.v_cache, buf_mtp_k_self_, buf_mtp_v_self_,
                               out_dst, buf_attn_part_lse_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc setBytes:&ns length:sizeof(ns) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, B, ns) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (ns > 1u) {
                barrier();
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_attn_combine_];
                bind_buffers(enc, {buf_attn_part_o_, buf_attn_part_lse_, buf_attn_out_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc setBytes:&ns length:sizeof(ns) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads_, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_attn_];
            bind_buffers(enc, {buf_q_ready_, bs.k_cache, bs.v_cache, buf_mtp_k_self_, buf_mtp_v_self_, buf_attn_out_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_heads_, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        barrier();

        // summed += o_proj(attn)
        encode_bf16_mat(enc, bw.o_proj, D, q_dim, buf_attn_out_, 0, buf_mtp_res_, 0, B, true);
        barrier();

        // SwiGLU MLP -> buf_mtp_h_ (residual stays in buf_mtp_res_)
        encode_rmsnorm(enc, buf_mtp_res_, 0, bw.post_attn_layernorm, buf_mtp_normed_, 0, B);
        barrier();

        encode_bf16_mat(enc, bw.gate_proj, static_cast<uint32_t>(mtp_inter_), D, buf_mtp_normed_, 0, buf_mtp_mlp_g_, 0, B);
        encode_bf16_mat(enc, bw.up_proj,   static_cast<uint32_t>(mtp_inter_), D, buf_mtp_normed_, 0, buf_mtp_mlp_u_, 0, B);
        barrier();

        uint32_t n_mlp = B * static_cast<uint32_t>(mtp_inter_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_];
        bind_buffers(enc, {buf_mtp_mlp_g_, buf_mtp_mlp_u_, buf_mtp_mlp_g_});
        [enc setBytes:&n_mlp length:sizeof(n_mlp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_mlp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, bw.down_proj, D, static_cast<uint32_t>(mtp_inter_), buf_mtp_mlp_g_, 0, buf_mtp_h_, 0, B, false);
        barrier();
    }

    // 3. Final output norm: rms_norm(h + res, norm.weight) -> buf_mtp_normed_[0..7, D]
    {
        MtpAddNormParams fnp{B, D, 1u, 0u, rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_norm_];
        bind_buffers(enc, {buf_mtp_h_, buf_mtp_res_, mtp_output_norm_, buf_mtp_res_, buf_mtp_normed_});
        [enc setBytes:&fnp length:sizeof(fnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // 4. Markov RNN head: writes `count` draft tokens to buf_mtp_tok_ring_[1..count], with no CPU readback in between.
    uint32_t rank = static_cast<uint32_t>(mtp_markov_rank_);
    uint32_t rnn_in_dim = 2u * rank + 2u * D;
    uint32_t V = static_cast<uint32_t>(unpadded_vocab_size_);
    LinearWeight unembed_unpadded = unembed_;
    unembed_unpadded.out_dim = V;

    uint32_t markov_V = mtp_markov_w1_.shape.empty()
        ? V : std::min<uint32_t>(static_cast<uint32_t>(vocab_size_), static_cast<uint32_t>(mtp_markov_w1_.shape[0]));

    for (int s = 0; s < count; ++s) {
        uint32_t step_u = static_cast<uint32_t>(s);
        MarkovPrepParams mpp{rank, D, step_u, step_u, markov_V, static_cast<uint32_t>(mtp_block_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_markov_prep_];
        bind_buffers(enc, {buf_mtp_rnn_state_, mtp_markov_w1_, buf_mtp_tok_ring_, buf_mtp_normed_, buf_mtp_markov_ctx_,
                           buf_mtp_rnn_in_});
        [enc setBytes:&mpp length:sizeof(mpp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(rnn_in_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, mtp_markov_rnn_w_, 3u * rank, rnn_in_dim, buf_mtp_rnn_in_, 0, buf_mtp_rnn_out_, 0, 1u);
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_markov_gate_];
        bind_buffers(enc, {buf_mtp_rnn_out_, mtp_markov_rnn_b_, buf_mtp_rnn_state_, buf_mtp_signal_});
        [enc setBytes:&rank length:sizeof(rank) atIndex:4];
        [enc setBytes:&step_u length:sizeof(step_u) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // logits = unembed @ (h[s+1] + hidden_out.weight @ signal + hidden_out.bias)
        encode_bf16_mat(enc, mtp_markov_hid_w_, D, rank, buf_mtp_signal_, 0, buf_proj_out_, 0, 1u);
        barrier();

        size_t h_step_off = static_cast<size_t>(s + 1) * D * sizeof(float);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_h_bias_];
        bind_buffers(enc, {{buf_mtp_normed_, h_step_off}, buf_proj_out_, mtp_markov_hid_b_, buf_mtp_eff_h_});
        [enc setBytes:&D length:sizeof(D) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_dyn_lmhead_argmax(enc, unembed_unpadded, buf_mtp_eff_h_, 0, 1u,
                                 buf_mtp_tok_ring_, static_cast<size_t>(s + 1) * sizeof(uint32_t));
        barrier();
    }
}

void Inkling2Model::encode_rollback_conv_tapes(id blit_id, int kept_minus_one) {
    id<MTLBlitCommandEncoder> blit = blit_id;
    size_t kv_bytes = 3ull * static_cast<size_t>(num_kv_heads_ * head_dim_) * sizeof(float);
    size_t d_bytes  = 3ull * static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t kv_off = static_cast<size_t>(kept_minus_one) * kv_bytes;
    size_t d_off  = static_cast<size_t>(kept_minus_one) * d_bytes;
    for (const auto& vs : visit_states_) {
        [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_k    sourceOffset:kv_off toBuffer:(id<MTLBuffer>)vs.conv_k    destinationOffset:0 size:kv_bytes];
        [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_v    sourceOffset:kv_off toBuffer:(id<MTLBuffer>)vs.conv_v    destinationOffset:0 size:kv_bytes];
        [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_attn sourceOffset:d_off  toBuffer:(id<MTLBuffer>)vs.conv_attn destinationOffset:0 size:d_bytes];
        [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_mlp  sourceOffset:d_off  toBuffer:(id<MTLBuffer>)vs.conv_mlp  destinationOffset:0 size:d_bytes];
    }
}

void Inkling2Model::rollback_conv_tapes(int kept_minus_one) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_rollback_conv_tapes(blit, kept_minus_one);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling conv rollback error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
}

void Inkling2Model::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    if (needed_tokens <= full_kv_cap_) return;

    int new_cap = std::max(full_kv_cap_, 1024);
    while (new_cap < needed_tokens && new_cap < max_seq_len_) {
        new_cap = (new_cap <= max_seq_len_ / 2) ? (new_cap * 2) : max_seq_len_;
    }
    if (new_cap < needed_tokens) new_cap = max_seq_len_;

    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t row_bytes = kv_dim * sizeof(uint16_t);
    const size_t new_kv_sz = static_cast<size_t>(new_cap) * row_bytes;
    const size_t keep_main = static_cast<size_t>(std::max(0, std::min(pos_, full_kv_cap_))) * row_bytes;
    const size_t keep_mtp  = static_cast<size_t>(std::max(0, std::min(mtp_pos_, full_kv_cap_))) * row_bytes;

    struct PendingSwap {
        id new_k = nil;
        id new_v = nil;
    };
    std::vector<PendingSwap> main_swaps(visit_states_.size());
    std::vector<PendingSwap> mtp_swaps(mtp_states_.size());

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (size_t v = 0; v < visit_states_.size(); ++v) {
            const VisitState& vs = visit_states_[v];
            if (vs.is_sliding) continue;
            id nk = ctx_.alloc_private(new_kv_sz);
            id nv = ctx_.alloc_private(new_kv_sz);
            if (keep_main > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)vs.k_cache sourceOffset:0 toBuffer:(id<MTLBuffer>)nk destinationOffset:0 size:keep_main];
                [blit copyFromBuffer:(id<MTLBuffer>)vs.v_cache sourceOffset:0 toBuffer:(id<MTLBuffer>)nv destinationOffset:0 size:keep_main];
            }
            main_swaps[v] = {nk, nv};
        }
        if (mtp_loaded_) {
            for (size_t b = 0; b < mtp_states_.size(); ++b) {
                const DraftBlockState& bs = mtp_states_[b];
                if (bs.is_sliding) continue;
                id nk = ctx_.alloc_private(new_kv_sz);
                id nv = ctx_.alloc_private(new_kv_sz);
                if (keep_mtp > 0) {
                    [blit copyFromBuffer:(id<MTLBuffer>)bs.k_cache sourceOffset:0 toBuffer:(id<MTLBuffer>)nk destinationOffset:0 size:keep_mtp];
                    [blit copyFromBuffer:(id<MTLBuffer>)bs.v_cache sourceOffset:0 toBuffer:(id<MTLBuffer>)nv destinationOffset:0 size:keep_mtp];
                }
                mtp_swaps[b] = {nk, nv};
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("Inkling2Model: failed to grow KV cache to " + std::to_string(new_cap) + " tokens");
        }
    }

    size_t delta_bytes = 0;
    for (size_t v = 0; v < visit_states_.size(); ++v) {
        VisitState& vs = visit_states_[v];
        if (vs.is_sliding) continue;
        delta_bytes += 2ull * static_cast<size_t>(new_cap - vs.kv_cap) * row_bytes;
        vs.k_cache = main_swaps[v].new_k;
        vs.v_cache = main_swaps[v].new_v;
        vs.kv_cap = new_cap;
    }
    if (mtp_loaded_) {
        for (size_t b = 0; b < mtp_states_.size(); ++b) {
            DraftBlockState& bs = mtp_states_[b];
            if (bs.is_sliding) continue;
            delta_bytes += 2ull * static_cast<size_t>(new_cap - bs.kv_cap) * row_bytes;
            bs.k_cache = mtp_swaps[b].new_k;
            bs.v_cache = mtp_swaps[b].new_v;
            bs.kv_cap = new_cap;
        }
    }
    full_kv_cap_ = new_cap;
    info_.kv_cache_bytes += delta_bytes;
}

const float* Inkling2Model::forward_impl(
    const int* tokens, int n_tokens, int* out_argmax, StepStats* stats, bool skip_logits
) {
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (n_tokens > max_seq_len_ - pos_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    ensure_kv_capacity(pos_ + n_tokens);

    auto t0 = std::chrono::steady_clock::now();
    bool completed = false;
    struct ForwardGuard {
        Inkling2Model* self;
        bool* ok;
        ~ForwardGuard() {
            if (!*ok) self->reset();
        }
    } guard{this, &completed};
    int offset = 0;
    while (offset < n_tokens) {
        int m = std::min(chunk_size_, n_tokens - offset);
        bool is_last = (offset + m == n_tokens);
        int* dst_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (int i = 0; i < m; ++i) {
            int tid = tokens[offset + i];
            dst_ids[i] = (tid >= 0 && tid < vocab_size_) ? tid : 0;
        }

        @autoreleasepool {
            if (ink_prof_enabled()) {
                ProfCtx prof;
                prof.ctx = &ctx_;
                encode_chunk(nil, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, mtp_loaded_,
                             &prof, skip_logits);
                if (mtp_loaded_) {
                    prof.mark(ProfCtx::MTP_OBS);
                    encode_mtp_observe(prof.enc, m, pos_);
                }
                prof.finish_and_print(m > 1 ? "prefill_chunk" : "decode", m, pos_);
            } else {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, mtp_loaded_,
                             nullptr, skip_logits);
                if (mtp_loaded_) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_mtp_observe(enc, m, pos_);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    throw std::runtime_error(std::string("Metal command buffer error: ") +
                                             [[cb.error localizedDescription] UTF8String]);
                }
            }
        }
        token_history_.insert(token_history_.end(), tokens + offset, tokens + offset + m);
        pos_ += m;
        if (mtp_loaded_) mtp_pos_ += m;
        offset += m;
    }
    completed = true;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = n_tokens;
    }
    if (out_argmax) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

const float* Inkling2Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    return forward_impl(tokens, n_tokens, out_argmax, stats, /*skip_logits=*/false);
}

int Inkling2Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    forward_impl(&token, 1, &next_tok, stats, /*skip_logits=*/true);
    return next_tok;
}

void Inkling2Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    int K = mtp_depth_; // 1..3 draft tokens; the verify chunk has M = K + 1 <= 4 rows
    if (max_spec_tokens_ > 0) {
        K = std::min(K, max_spec_tokens_ - 1);
    }
    const int rem_seq = max_seq_len_ - pos_;
    if (rem_seq > 1) {
        K = std::min(K, rem_seq - 1);
    } else {
        K = 0;
    }
    if (!mtp_loaded_ || K <= 0 || K + 1 > rem_seq) {
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    int M = K + 1;
    int pre_pos = pos_;
    ensure_kv_capacity(pos_ + M);

    uint32_t* ring = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_mtp_tok_ring_ contents]);
    int safe_anchor = (anchor_token >= 0 && anchor_token < vocab_size_) ? anchor_token : 0;
    ring[0] = static_cast<uint32_t>(safe_anchor);

    // The drafter propose (draft blocks and K Markov steps) and the M-token verify run in one command buffer.
    @autoreleasepool {
        if (ink_prof_enabled()) {
            ProfCtx prof;
            prof.ctx = &ctx_;
            prof.mark(ProfCtx::MTP_PROP);
            encode_mtp_propose(prof.enc, anchor_token, K);
            [prof.enc endEncoding];
            [prof.cb commit];
            prof.cbs.push_back({ProfCtx::MTP_PROP, prof.cb});
            prof.enc = nil;
            prof.cb = nil;

            id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_tok_ring_ sourceOffset:0
                        toBuffer:(id<MTLBuffer>)buf_token_ids_ destinationOffset:0
                            size:static_cast<size_t>(M) * sizeof(uint32_t)];
            [blit endEncoding];
            [bcb commit];
            prof.cbs.push_back({ProfCtx::MTP_PROP, bcb});

            encode_chunk(nil, M, pre_pos, true, true, true, true, true, &prof);
            prof.finish_and_print("mtp_verify", M, pre_pos);
        } else {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_mtp_propose(enc, anchor_token, K);
            [enc endEncoding];

            // Blit copy: token ids are integers, and a float copy kernel under fast-math may not preserve their bits.
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_tok_ring_ sourceOffset:0
                        toBuffer:(id<MTLBuffer>)buf_token_ids_ destinationOffset:0
                            size:static_cast<size_t>(M) * sizeof(uint32_t)];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc2, M, pre_pos, true, true, true, true, true);
            [enc2 endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal Inkling MTP error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
    }

    // Greedy verification via shared SpecRunner: accept drafts while matching target argmax, stopping at EOS.
    const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
    int verify_toks[8];
    for (int j = 0; j < M && j < 8; ++j) verify_toks[j] = static_cast<int>(ring[j]);
    const spec::LinearVerifyOutcome vo = spec::verify_greedy_linear(
        K, verify_toks, preds, info_.eos_token_ids, out_tokens);
    const int accepted = vo.accepted;

    // `verify_greedy_linear` does not increment `accepted` for the matching EOS token itself, so `verify_toks[0]`
    // (the anchor) plus the `accepted` non-EOS draft tokens (`accepted + 1` rows in [1..M]) were always consumed.
    const int kept = accepted + 1;
    // The sliding KV ring has slack beyond the window (see sliding_ring_cap), so the rejected rows did not overwrite
    // slots inside it. Merge optional conv-tape rollback blit + drafter observe into a single command buffer.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        if (kept < M) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            encode_rollback_conv_tapes(blit, kept - 1);
            [blit endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_mtp_observe(enc, kept, pre_pos);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling MTP observe error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
        if (ink_prof_enabled()) {
            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            std::fprintf(stderr, "[INK_PROF] mtp_obs_rb M=%d pos=%d kept=%d total_gpu=%.2f ms\n", M, pre_pos, kept, dt);
        }
    }

    token_history_.insert(token_history_.end(), verify_toks, verify_toks + kept);
    pos_ = pre_pos + kept;
    mtp_pos_ = pre_pos + kept;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = kept;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = K;
    }
}

bool Inkling2Model::has_pending_save() const {
    return save_in_flight_.load(std::memory_order_acquire);
}

void Inkling2Model::wait_pending_save() {
    if (save_thread_.joinable()) {
        save_thread_.join();
    }
    save_in_flight_.store(false, std::memory_order_release);
}

size_t Inkling2Model::ram_snapshot_budget_bytes() const noexcept {
    const MemoryPressureLevel cur_lvl = MemoryGovernor::instance().pressure();
    const uint8_t pend = pending_pressure_shed_.load(std::memory_order_acquire);
    const MemoryPressureLevel eff_pressure =
        static_cast<MemoryPressureLevel>(std::max<uint8_t>(static_cast<uint8_t>(cur_lvl), pend));
    return state_bank::monolithic_ram_snapshot_budget_bytes(
        ctx_.recommended_max_working_set_size(),
        info_.mapped_weight_bytes,
        info_.kv_cache_bytes,
        eff_pressure);
}

bool Inkling2Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    wait_pending_save();

    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);

    size_t total_state = 0;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos_ >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos_);
        total_state += 2ull * kv_rows * kv_dim * sizeof(uint16_t) + 2ull * conv_kv_bytes + 2ull * conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos_ >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos_);
            total_state += 2ull * kv_rows * kv_dim * sizeof(uint16_t);
        }
        total_state += mctx_sz; // buf_mtp_markov_ctx_
    }

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash = compute_model_hash(info_);
    hdr.pos = static_cast<uint32_t>(pos_);
    hdr.reserved = mtp_loaded_ ? (0x80000000u | static_cast<uint32_t>(mtp_pos_)) : 0u;
    hdr.state_bytes = total_state;
    const MultimodalCacheMeta meta{0, 0u};
    const std::vector<uint64_t> no_images;
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

    const auto mem_budgets = MemoryGovernor::compute_budgets(ctx_.recommended_max_working_set_size());
    const size_t stream_staging_cap = std::max<size_t>(mem_budgets.micache_staging_bytes, 4ull << 20u);
    const uint64_t tmp_seq = save_tmp_seq_.fetch_add(1u, std::memory_order_relaxed);

    // Async single-buffer staging cap: on >=32 GiB Macs under NORMAL pressure, blit into a temporary shared
    // buffer (~4-6 ms) and write/fsync/rename on a background thread (matching Qwen4Model) so prefill TTFT
    // never blocks on 1+ GB SSD I/O. Falls back to bounded 64 MiB streaming on tight-RAM hosts, memory pressure,
    // very large contexts, or when MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES forces streaming.
    size_t async_stage_cap = state_io::micache_staging_threshold_bytes(ctx_.recommended_max_working_set_size());
    if (std::getenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES") == nullptr) {
        const size_t ram_budget = ram_snapshot_budget_bytes();
        if (ram_budget > 0u &&
            mem_budgets.micache_staging_bytes >= (64ull << 20u) &&
            MemoryGovernor::instance().pressure() == MemoryPressureLevel::NORMAL) {
            async_stage_cap = std::max<size_t>(async_stage_cap, std::min<size_t>(ram_budget / 2u, 2ull << 30u));
        }
    }

    if (total_state <= async_stage_cap) {
        @autoreleasepool {
            id<MTLBuffer> stage = ctx_.alloc_shared_uninit(total_state);
            if (stage != nil) {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                encode_state_copy_out(blit, stage, pos_, mtp_pos_);
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

                std::shared_ptr<void> stage_owner((void*)CFBridgingRetain(stage), [](void* p) {
                    if (p) CFRelease(p);
                });
                const void* stage_ptr = [stage contents];
                std::vector<int> toks_copy = tokens;
                std::string path_copy = path;
                try {
                    save_in_flight_.store(true, std::memory_order_release);
                    save_thread_ = std::thread([this, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta,
                                                no_images, v3_ext, tmp_seq, toks_copy = std::move(toks_copy),
                                                path_copy = std::move(path_copy), total_state]() mutable {
                        struct SaveFlagGuard {
                            std::atomic<bool>& flag;
                            ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                        } flag_guard{save_in_flight_};
                        (void)state_io::write_micache_v3_atomic(
                            path_copy, tmp_seq, hdr, toks_copy, meta, no_images, v3_ext,
                            stage_ptr, total_state, /*log_errors=*/false);
                    });
                    return true;
                } catch (...) {
                    save_in_flight_.store(false, std::memory_order_release);
                    return state_io::write_micache_v3_atomic(
                        path, tmp_seq, hdr, tokens, meta, no_images, v3_ext,
                        stage_ptr, total_state, /*log_errors=*/true);
                }
            }
        }
    }

    state_io::MicacheStreamWriter writer;
    if (!writer.open(path, tmp_seq)) return false;
    uint64_t v3_ext_off = 0, state_base_off = 0;
    if (!writer.write_v3_prefix(hdr, tokens, meta, no_images, v3_ext, v3_ext_off, state_base_off)) return false;

    bool ok = true;
    const size_t stage_sz = std::min<size_t>(stream_staging_cap, total_state);
    @autoreleasepool {
        id<MTLBuffer> stage = ctx_.alloc_shared_uninit(stage_sz);
        if (stage == nil) return false;
        const uint8_t* sp = static_cast<const uint8_t*>([stage contents]);
        state_io::BlitStreamBatcher batcher(ctx_, stage, sp, stage_sz, writer);

        size_t off = 0;
        for (const auto& vs : visit_states_) {
            if (!ok) break;
            const size_t kv_rows = (vs.is_sliding && pos_ >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos_);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            ok = batcher.enqueue(vs.k_cache,   kv_sz,         kv_sz,         state_base_off + off); off += kv_sz;
            if (ok) ok = batcher.enqueue(vs.v_cache,   kv_sz,         kv_sz,         state_base_off + off); off += kv_sz;
            if (ok) ok = batcher.enqueue(vs.conv_k,    conv_kv_bytes, conv_kv_bytes, state_base_off + off); off += conv_kv_bytes;
            if (ok) ok = batcher.enqueue(vs.conv_v,    conv_kv_bytes, conv_kv_bytes, state_base_off + off); off += conv_kv_bytes;
            if (ok) ok = batcher.enqueue(vs.conv_attn, conv_d_bytes,  conv_d_bytes,  state_base_off + off); off += conv_d_bytes;
            if (ok) ok = batcher.enqueue(vs.conv_mlp,  conv_d_bytes,  conv_d_bytes,  state_base_off + off); off += conv_d_bytes;
        }
        if (ok && mtp_loaded_) {
            for (const auto& bs : mtp_states_) {
                if (!ok) break;
                const size_t kv_rows = (bs.is_sliding && mtp_pos_ >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos_);
                const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
                if (kv_sz > 0) {
                    ok = batcher.enqueue(bs.k_cache, kv_sz, kv_sz, state_base_off + off); off += kv_sz;
                    if (ok) ok = batcher.enqueue(bs.v_cache, kv_sz, kv_sz, state_base_off + off); off += kv_sz;
                }
            }
            if (ok) ok = batcher.enqueue(buf_mtp_markov_ctx_, mctx_sz, mctx_sz, state_base_off + off);
        }
        if (ok) ok = batcher.flush();
    }
    if (!ok) return false;
    return writer.finalize_and_rename(hdr, tokens, meta, no_images, v3_ext, v3_ext_off, state_base_off, total_state);
}

bool Inkling2Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    wait_pending_save();
    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf{};
    if (!reader.open_and_parse(path, compute_model_hash(info_), static_cast<uint32_t>(max_seq_len_),
                               /*require_v3=*/false, /*allow_images=*/false, /*log_errors=*/true, pf)) {
        return false;
    }

    const PrefixCacheHeader& hdr = pf.hdr;
    const bool has_mtp_payload = (hdr.reserved & 0x80000000u) != 0u;
    const uint32_t saved_mtp_pos_u = hdr.reserved & 0x7FFFFFFFu;
    if (has_mtp_payload != mtp_loaded_) return false;
    if (has_mtp_payload && saved_mtp_pos_u != hdr.pos) return false;
    const int saved_mtp_pos = static_cast<int>(saved_mtp_pos_u);
    ensure_kv_capacity(static_cast<int>(hdr.pos));

    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t expected_state = 0;
    for (const auto& vs : visit_states_) {
        if (!vs.is_sliding && hdr.pos > static_cast<uint32_t>(vs.kv_cap)) return false;
        const size_t kv_rows = (vs.is_sliding && static_cast<int>(hdr.pos) >= vs.kv_cap)
            ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(hdr.pos);
        expected_state += 2ull * kv_rows * kv_dim * sizeof(uint16_t) + 2ull * conv_kv_bytes + 2ull * conv_d_bytes;
    }
    if (has_mtp_payload) {
        for (const auto& bs : mtp_states_) {
            if (!bs.is_sliding && saved_mtp_pos_u > static_cast<uint32_t>(bs.kv_cap)) return false;
            const size_t kv_rows = (bs.is_sliding && saved_mtp_pos >= bs.kv_cap)
                ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(saved_mtp_pos);
            expected_state += 2ull * kv_rows * kv_dim * sizeof(uint16_t);
        }
        expected_state += mctx_sz;
    }
    if (expected_state == 0 || hdr.state_bytes != expected_state) return false;

    const uint8_t* base = reader.data();
    std::vector<int> loaded_tokens(hdr.pos);
    std::memcpy(loaded_tokens.data(), base + sizeof(PrefixCacheHeader), pf.tok_bytes);

    @autoreleasepool {
        id<MTLBuffer> stage = (pf.data_off % 16u == 0u)
            ? [(id<MTLDevice>)ctx_.device() newBufferWithBytesNoCopy:reader.raw_mapped()
                                                              length:reader.map_len()
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil]
            : nil;
        size_t off = pf.data_off;
        if (!stage) {
            stage = ctx_.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + pf.data_off, hdr.state_bytes);
            off = 0;
        }

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& vs : visit_states_) {
            const size_t kv_rows = (vs.is_sliding && static_cast<int>(hdr.pos) >= vs.kv_cap)
                ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(hdr.pos);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.k_cache   destinationOffset:0 size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.v_cache   destinationOffset:0 size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_k    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_v    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_attn destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_mlp  destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
        }
        if (has_mtp_payload && mtp_loaded_) {
            for (const auto& bs : mtp_states_) {
                const size_t kv_rows = (bs.is_sliding && saved_mtp_pos >= bs.kv_cap)
                    ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(saved_mtp_pos);
                const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
                if (kv_sz > 0) {
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)bs.k_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)bs.v_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
                }
            }
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)buf_mtp_markov_ctx_ destinationOffset:0 size:mctx_sz]; off += mctx_sz;
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
    }

    out_tokens = std::move(loaded_tokens);
    token_history_ = out_tokens;
    pos_ = static_cast<int>(hdr.pos);
    mtp_pos_ = (has_mtp_payload && mtp_loaded_) ? saved_mtp_pos : 0;
    return true;
}

size_t Inkling2Model::compute_state_bytes(int pos, int mtp_pos) const {
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t total = 0;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        total += 2ull * kv_rows * kv_dim * sizeof(uint16_t) + 2ull * conv_kv_bytes + 2ull * conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            total += 2ull * kv_rows * kv_dim * sizeof(uint16_t);
        }
        total += mctx_sz;
    }
    return total;
}

void Inkling2Model::encode_state_copy_out(id blit_id, id dst_buf, int pos, int mtp_pos) const {
    id<MTLBlitCommandEncoder> blit = blit_id;
    id<MTLBuffer> dst = dst_buf;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t off = 0;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
        if (kv_sz > 0) {
            [blit copyFromBuffer:(id<MTLBuffer>)vs.k_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:(id<MTLBuffer>)vs.v_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
        }
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_k    sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_v    sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_attn sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_d_bytes];  off += conv_d_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_mlp  sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_d_bytes];  off += conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            if (kv_sz > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)bs.k_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
                [blit copyFromBuffer:(id<MTLBuffer>)bs.v_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
            }
        }
        [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_markov_ctx_ sourceOffset:0 toBuffer:dst destinationOffset:off size:mctx_sz];
    }
}

void Inkling2Model::encode_state_copy_in(id blit_id, id src_buf, size_t base_off, int pos, int mtp_pos) const {
    id<MTLBlitCommandEncoder> blit = blit_id;
    id<MTLBuffer> src = src_buf;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t off = base_off;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
        if (kv_sz > 0) {
            [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.k_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.v_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
        }
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_k    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_v    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_attn destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_mlp  destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            if (kv_sz > 0) {
                [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)bs.k_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
                [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)bs.v_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
            }
        }
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)buf_mtp_markov_ctx_ destinationOffset:0 size:mctx_sz];
    }
}

void Inkling2Model::service_snapshot_pressure_and_volatility() {
    const uint8_t shed_lvl = pending_pressure_shed_.exchange(0u, std::memory_order_acq_rel);
    const uint8_t cur_lvl  = static_cast<uint8_t>(MemoryGovernor::instance().pressure());
    const MemoryPressureLevel eff_pressure = static_cast<MemoryPressureLevel>(std::max(shed_lvl, cur_lvl));

    if (eff_pressure >= MemoryPressureLevel::CRITICAL) {
        for (auto& s : ram_snapshots_) {
            if (!s.valid || s.pin_priority >= 2) continue;
            state_bank::discard_and_release_buffer(s.state_buf);
            s.valid = false;
        }
    }

    const size_t hot_keep = state_bank::hot_nonvolatile_snapshot_budget(
        ctx_.recommended_max_working_set_size(), eff_pressure, ram_snapshots_.size());
    const auto to_demote = state_bank::select_volatile_demotion_indices(
        ram_snapshots_, hot_keep,
        [](const RamSnapshot& s) { return s.valid && s.state_buf != nil; });
    for (size_t idx : to_demote) {
        state_bank::mark_buffer_volatile(ram_snapshots_[idx].state_buf);
    }
}

bool Inkling2Model::save_ram_snapshot(const std::vector<int>& tokens,
                                      const std::vector<uint64_t>& image_hashes,
                                      int pin_priority) {
    if (!image_hashes.empty() || pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    service_snapshot_pressure_and_volatility();

    const size_t bytes = compute_state_bytes(pos_, mtp_pos_);
    if (bytes == 0u) return false;
    const size_t ram_budget = ram_snapshot_budget_bytes();
    if (ram_budget == 0u || bytes > ram_budget) return false;

    for (auto& s : ram_snapshots_) {
        if (s.valid && s.state_buf != nil && s.position == pos_ && s.tokens == tokens) {
            if (!state_bank::pin_buffer_nonvolatile(s.state_buf)) {
                state_bank::discard_and_release_buffer(s.state_buf);
                s.state_bytes = 0u;
                s.valid = false;
                continue;
            }
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            service_snapshot_pressure_and_volatility();
            return true;
        }
    }

    // Enforce total snapshot pool byte budget (`ram_budget`): evict lowest-priority / LRU slots
    // first, never evicting a higher-priority pinned slot for a lower-priority snapshot.
    auto total_valid_bytes = [&]() -> size_t {
        size_t sum = 0u;
        for (const auto& s : ram_snapshots_) {
            if (s.valid && s.state_buf != nil) sum += s.state_bytes;
        }
        return sum;
    };
    while (total_valid_bytes() + bytes > ram_budget) {
        size_t victim = ram_snapshots_.size();
        for (size_t i = 0u; i < ram_snapshots_.size(); ++i) {
            const auto& s = ram_snapshots_[i];
            if (!s.valid || s.state_buf == nil) continue;
            if (s.pin_priority > pin_priority) continue;
            if (victim == ram_snapshots_.size() ||
                s.pin_priority < ram_snapshots_[victim].pin_priority ||
                (s.pin_priority == ram_snapshots_[victim].pin_priority &&
                 s.last_used_seq < ram_snapshots_[victim].last_used_seq)) {
                victim = i;
            }
        }
        if (victim == ram_snapshots_.size()) return false;
        state_bank::discard_and_release_buffer(ram_snapshots_[victim].state_buf);
        ram_snapshots_[victim].state_bytes = 0u;
        ram_snapshots_[victim].valid = false;
    }

    const size_t slot = state_bank::select_capture_slot(
        ram_snapshots_, MAX_RAM_SNAPSHOTS, [](const RamSnapshot& s) { return s.valid && s.state_buf != nil; });
    if (ram_snapshots_[slot].valid && ram_snapshots_[slot].pin_priority > pin_priority) {
        return false;
    }

    @autoreleasepool {
        RamSnapshot& s = ram_snapshots_[slot];
        if (s.state_buf != nil) {
            state_bank::discard_and_release_buffer(s.state_buf);
            s.state_bytes = 0u;
            s.valid = false;
        }
        id buf = ctx_.alloc_private(bytes);
        if (buf == nil) return false;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_out(blit, buf, pos_, mtp_pos_);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            state_bank::discard_and_release_buffer(buf);
            return false;
        }
        s.tokens = tokens;
        s.position = pos_;
        s.mtp_pos = mtp_pos_;
        s.state_buf = buf;
        s.state_bytes = bytes;
        s.pin_priority = pin_priority;
        s.last_used_seq = ++ram_snap_seq_;
        s.valid = true;
    }
    service_snapshot_pressure_and_volatility();
    return true;
}

int Inkling2Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                             std::vector<int>& out_tokens,
                                             const std::vector<uint64_t>& target_image_hashes,
                                             std::vector<uint64_t>* out_image_hashes) {
    if (out_image_hashes) out_image_hashes->clear();
    if (!target_image_hashes.empty() || target_tokens.size() <= 1u || ram_snapshots_.empty()) return 0;
    service_snapshot_pressure_and_volatility();

    std::vector<size_t> cands;
    cands.reserve(ram_snapshots_.size());
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        const RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid || s.state_buf == nil) continue;
        // Strictly shorter than target_tokens (matching Qwen4Model) so callers always score at least 1 final token.
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (static_cast<int>(s.tokens.size()) != s.position) continue;
        if (std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) {
            cands.push_back(i);
        }
    }
    if (cands.empty()) return 0;
    state_bank::sort_restore_candidates(ram_snapshots_, cands);

    int best_slot = -1;
    for (size_t idx : cands) {
        RamSnapshot& cand = ram_snapshots_[idx];
        if (!state_bank::pin_buffer_nonvolatile(cand.state_buf)) {
            state_bank::discard_and_release_buffer(cand.state_buf);
            cand.valid = false;
            continue;
        }
        best_slot = static_cast<int>(idx);
        break;
    }
    if (best_slot < 0) return 0;

    RamSnapshot& s = ram_snapshots_[static_cast<size_t>(best_slot)];
    ensure_kv_capacity(s.position);
    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_in(blit, s.state_buf, 0u, s.position, s.mtp_pos);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = (cb.error == nil && cb.status == MTLCommandBufferStatusCompleted);
    }
    if (!ok) {
        state_bank::mark_buffer_volatile(s.state_buf);
        return 0;
    }

    pos_ = s.position;
    mtp_pos_ = s.mtp_pos;
    out_tokens = s.tokens;
    token_history_ = s.tokens;
    s.last_used_seq = ++ram_snap_seq_;
    service_snapshot_pressure_and_volatility();
    return pos_;
}

void Inkling2Model::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        state_bank::discard_and_release_buffer(s.state_buf);
        s = RamSnapshot{};
    }
    ram_snapshots_.clear();
}

} // namespace mi
