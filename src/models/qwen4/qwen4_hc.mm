// Qwen4 hyper-connection residual (layers.py GatedResidual, _inject; model.py tile and hyper_connection_mixer).
// Uses offline embedded shaders/tfc/tfc_hc_ple.metal (specialized via MTLFunctionConstantValues in init()).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "qwen4_hc_dispatch.hpp"
#include "mometal_fc.h"
#include "compute_pass.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4m {

namespace {

using namespace hc_detail;

struct HcShape {
    uint32_t D = 2048;
    uint32_t HC = 4;
    uint32_t R = 256;
};

struct HcTune {
    uint32_t down_rb = 4;
    uint32_t down_sps = 4;
    uint32_t up_nsg = 8;
    uint32_t mm_down_bm = 64, mm_down_bm_s = 16, mm_down_bn = 32;
    uint32_t mm_up_bm = 64, mm_up_bm_s = 16, mm_up_bd = 8, mm_up_bd_s = 8;
    uint32_t mm_small_max = 48;
    uint32_t mm_target_tgs = 512;
    uint32_t mm_target_tgs_s = 256;
    uint32_t mm_min_steps = 4;
};

struct HcGrid { uint32_t x = 1, y = 1, z = 1, threads = 32; };

bool hc_supported(const HcShape& s, const HcTune& t, std::string* why_not) {
    const char* bad = nullptr;
    if (s.D == 0 || s.HC == 0 || s.R == 0) bad = "zero dimension";
    else if (s.HC > 8u) bad = "HC > 8 not supported by offline TFC kernels";
    else if (s.D % 1024u != 0 || s.D > 8192u) bad = "D must be a multiple of 1024 (<= 8192)";
    else if (s.HC * s.D > 32768u) bad = "HC * D > 32768";
    else if (s.HC * t.down_sps > 32u) bad = "HC * down_sps > 32";
    else if (t.down_sps == 0 || s.D % (512u * t.down_sps) != 0) bad = "D % (512 * down_sps) != 0";
    else if (s.R < 64u || s.R > 512u || s.R % 64u != 0 || 32u % (s.R / 32u) != 0)
        bad = "R must be 64, 128, 256 or 512";
    else if (s.D % (t.up_nsg * (32u / (s.R / 32u))) != 0) bad = "D % (up_nsg * dps) != 0";
    else if (s.R % t.mm_down_bn != 0) bad = "R % mm_down_bn != 0";
    else if (64u % s.HC != 0 || s.D % (64u / s.HC) != 0) bad = "HC must divide 64 and 64 / HC divide D";
    if (bad == nullptr) return true;
    if (why_not != nullptr) *why_not = std::string("hc: ") + bad;
    return false;
}

bool hc_mm_small(const HcTune& t, uint32_t M) { return M <= t.mm_small_max; }

uint32_t hc_split_k_t(const HcShape& s, uint32_t M) {
    const uint32_t tiles = (s.R / 64u) * ((M + 63u) / 64u), K = s.HC * s.D;
    uint32_t sk = 1;
    while (tiles * sk * 2u <= 640u && K % (sk * 2u * 64u) == 0u && K / (sk * 2u) >= 512u) sk *= 2u;
    return sk;
}

uint32_t hc_split_k(const HcShape& s, const HcTune& t, uint32_t M) {
    const bool small = hc_mm_small(t, M);
    const uint32_t bm = small ? t.mm_down_bm_s : t.mm_down_bm, bk = 64u, min_cols = 64u * t.mm_min_steps;
    const uint32_t tiles = (s.R / t.mm_down_bn) * ((M + bm - 1u) / bm), K = s.HC * s.D;
    uint32_t sk = 1;
    const uint32_t target = small ? t.mm_target_tgs_s : t.mm_target_tgs;
    while (tiles * sk * 2u <= target && K % (sk * 2u * bk) == 0u && K / (sk * 2u) >= min_cols) sk *= 2u;
    return sk;
}

HcGrid hc_grid(int role, const HcShape& s, const HcTune& t, uint32_t M) {
    HcGrid g;
    const uint32_t elems = M * s.HC * (s.D / 4u);
    switch (role) {
        case HC_TILE:
        case HC_INJECT: g.threads = 256; g.x = (elems + 255u) / 256u; break;
        case HC_DOWNV_C1: case HC_DOWNV_C2: case HC_DOWNV_C3: case HC_DOWNV_C4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + s.HC + t.down_rb - 1u) / t.down_rb; break;
        case HC_DOWNV_F1: case HC_DOWNV_F2: case HC_DOWNV_F3: case HC_DOWNV_F4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + t.down_rb - 1u) / t.down_rb; break;
        case HC_UPV1: case HC_UPV2: case HC_UPV3: case HC_UPV4:
            g.threads = t.up_nsg * 32u;
            g.x = s.D / (t.up_nsg * (32u / (s.R / 32u)));
            break;
        case HC_NORM_C: case HC_NORM_F: case HC_NORM_CI: g.threads = 256; g.x = M; break;
        case HC_DOWN_T: g.threads = 128; g.x = s.R / 64u; g.y = (M + 63u) / 64u; g.z = hc_split_k_t(s, M); break;
        case HC_UP_T: g.threads = 128; g.x = s.D / (64u / s.HC); g.y = (M + 63u) / 64u; break;
        case HC_DOWN_MM_S: {
            const uint32_t bm = t.mm_down_bm_s;
            g.threads = 128; g.x = s.R / t.mm_down_bn; g.y = (M + bm - 1u) / bm; g.z = hc_split_k(s, t, M);
            break;
        }
        case HC_REDUCE: g.threads = 256; g.x = (M * s.R + 31u) / 32u; break;
        case HC_UP_MM_S: {
            const uint32_t bm = t.mm_up_bm_s;
            g.threads = 128; g.x = s.D / t.mm_up_bd_s; g.y = (M + bm - 1u) / bm;
            break;
        }
        case HC_NORM_M8: case HC_NORM_CI8: g.threads = 256; g.x = M * s.HC; break;
        case HC_DOWN_C8:
        case HC_DOWN_T288_C8: g.threads = 512; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWN_F8:
        case HC_DOWN_T288_F8: g.threads = 512; g.x = (s.R + 7u) / 8u; break;
        case HC_UP_M8:
        case HC_UP_T288_M8: g.threads = 32u * std::min<uint32_t>(s.R / 64u, 8u); g.x = s.D / 8u; break;
        default: break;
    }
    return g;
}

id<MTLComputePipelineState> hc_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts,
    uint32_t imm_mask) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_hc_ple", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

int64_t numel(const mi::TensorView& t) { return t.numel(); }

}  // namespace

HcWeights load_hc(const mi::SafetensorsStore& st, const std::string& prefix,
                  const mi::QuantConfigMap* qcfg, uint32_t expected_r) {
    HcWeights w;
    w.norm = st.get(prefix + ".hc_norm.weight");
    if (w.norm.dtype != mi::DType::BF16) throw std::runtime_error(prefix + ".hc_norm.weight: expected bf16");
    const uint32_t expected_k = static_cast<uint32_t>(numel(w.norm));
    w.down = load_q4w(st, prefix + ".input_mix_weight_down", qcfg, expected_k);
    w.up = load_q4w(st, prefix + ".input_mix_weight_up", qcfg, expected_r);
    if (w.down.experts != 0 || w.up.experts != 0) throw std::runtime_error(prefix + ": expected 2-D mix weights");
    if (numel(w.norm) != static_cast<int64_t>(w.down.in) || w.up.out != w.down.in || w.up.in > w.down.out)
        throw std::runtime_error(prefix + ": hc_norm / input_mix_weight_down / input_mix_weight_up shapes disagree");
    return w;
}

struct HyperConn::Impl {
    Dims d;
    HcShape shape;
    HcTune tune;
    uint32_t small_max = 2u;
    uint32_t small_block = HC_MAX_MR;   // rows per small-path dispatch at most (MOMETAL_HC_SMALL_BLOCK)
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    uint32_t hc_cap = 4u, ni_cap = 8u, up_ks = 4u;
    id<MTLComputePipelineState> pso[2][HC_COUNT] = {};   // [aligned], Q4_G64 fast path
    mutable std::unordered_map<uint64_t, id<MTLComputePipelineState>> dyn_pso;
    id<MTLBuffer> a = nil, rinv = nil, n = nil, part = nil, inj_dummy = nil;

    // Cache nil for small multi-row pipelines that exceed the compiled threadgroup limit.
    id<MTLComputePipelineState> get_pso(int role, bool al, uint32_t qs) const {
        if (qs == 0u || role == HC_TILE || role == HC_INJECT || role == HC_REDUCE ||
            role == HC_NORM_F || role == HC_NORM_M8 || role == HC_NORM_CI8 ||
            role == HC_DOWN_T288_C8 || role == HC_DOWN_T288_F8 || role == HC_UP_T288_M8) {
            return pso[al ? 1 : 0][role];
        }
        const uint64_t key = (uint64_t(qs) << 16u) | (uint64_t(al ? 1u : 0u) << 8u) | uint64_t(role);
        auto it = dyn_pso.find(key);
        if (it != dyn_pso.end()) return it->second;

        const std::string hc_sfx = "_hc" + std::to_string(hc_cap);
        const std::vector<std::pair<uint32_t, uint32_t>> u32_all = {
            {mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
            {mi::fc::FC_DIM_N, d.R}, {mi::fc::FC_QUANT_SCHEME, qs}
        };
        const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, al}};
        id<MTLComputePipelineState> p = nil;
        if (role >= HC_DOWNV_C1 && role <= HC_DOWNV_C4) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_c" + std::to_string(role - HC_DOWNV_C1 + 1), u32_all, b_al, 0x7u);
        } else if (role >= HC_DOWNV_F1 && role <= HC_DOWNV_F4) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_f" + std::to_string(role - HC_DOWNV_F1 + 1), u32_all, b_al, 0x7u);
        } else if (role >= HC_UPV1 && role <= HC_UPV4) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_upv_m" + std::to_string(role - HC_UPV1 + 1) + hc_sfx, u32_all, b_al, 0x7u);
        } else if (role == HC_NORM_C) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_c_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        } else if (role == HC_NORM_CI) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        } else if (role == HC_DOWN_MM_S) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_down_mm_s", u32_all, b_al, 0x7u);
        } else if (role == HC_UP_MM_S) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_up_mm_s" + hc_sfx, u32_all, b_al, 0x7u);
        } else if (role == HC_DOWN_T) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t", u32_all, b_al, 0x7u);
        } else if (role == HC_UP_T) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t", u32_all, b_al, 0x7u);
        } else if (role == HC_DOWN_C8) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all,
                                {{mi::fc::FC_ALIGNED16, al}, {mi::fc::FC_ADD_RESIDUAL, true}}, 0x7u);
        } else if (role == HC_DOWN_F8) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all,
                                {{mi::fc::FC_ALIGNED16, al}, {mi::fc::FC_ADD_RESIDUAL, false}}, 0x7u);
        } else if (role == HC_UP_M8) {
            p = hc_tfc_pipeline(dev, lib, "tfc_hc_up_m8_ks" + std::to_string(up_ks) + hc_sfx, u32_all, b_al, 0x7u);
        } else {
            return pso[al ? 1 : 0][role];
        }
        const HcGrid g = hc_grid(role, shape, tune, 1);
        if (!hc_fits(role, al, qs, [p maxTotalThreadsPerThreadgroup], g.threads)) p = nil;
        dyn_pso.emplace(key, p);
        return p;
    }

    void dispatch(id<MTLComputeCommandEncoder> enc, int role, bool aligned, uint32_t M, uint32_t qs = 0u) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        [enc setComputePipelineState:get_pso(role, aligned, qs)];
        [enc dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
    }
    void dispatch_pass(mi::ComputePass& pass, int role, bool aligned, uint32_t M, uint32_t qs = 0u) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        pass.set_pipeline(get_pso(role, aligned, qs));
        pass.dispatch(MTLSizeMake(g.x, g.y, g.z), MTLSizeMake(g.threads, 1, 1));
    }
    static void barrier(id<MTLComputeCommandEncoder> enc) {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    static bool aligned(const Q4W& q) {
        return (q.w.offset % 16u) == 0u && (q.qspec.row_bytes(q.in) % 16u) == 0u;
    }
    void check(const HcWeights& w, bool combine, uint32_t M) const {
        const uint32_t K = d.HC * d.D;
        if (M > d.max_rows) throw std::invalid_argument("HyperConn: M above Dims::max_rows");
        if (w.down.in != K || w.down.out != d.R + (combine ? d.HC : 0u) || w.up.in != d.R || w.up.out != K ||
            numel(w.norm) != static_cast<int64_t>(K) || w.norm.dtype != mi::DType::BF16)
            throw std::invalid_argument(combine ? "HyperConn::encode_mix: weight shapes do not match Dims"
                                                : "HyperConn::encode_final: weight shapes do not match Dims");
    }
    void mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id<MTLBuffer> h, id<MTLBuffer> x, id<MTLBuffer> inject,
             uint32_t M, bool combine, id<MTLBuffer> y_inj = nil) const {
        check(w, combine, M);
        if (M == 0) return;
        mi::ComputePass pass(enc, enc.dispatchType == MTLDispatchTypeConcurrent);
        const uint32_t K = d.HC * d.D;
        const bool al_d = aligned(w.down), al_u = aligned(w.up);
        const uint32_t qs_d = w.down.scheme_code(), qs_u = w.up.scheme_code();
        id<MTLBuffer> inj = combine ? inject : inj_dummy;
        if (M <= small_max) {
            for (uint32_t m0 = 0, mr = 0; m0 < M; m0 += mr) {
                mr = hc_small_rows(std::min(small_block, M - m0), combine, [&](int role, bool down) {
                    return get_pso(role, down ? al_d : al_u, down ? qs_d : qs_u) != nil;
                });
                const int down = (combine ? HC_DOWNV_C1 : HC_DOWNV_F1) + static_cast<int>(mr - 1);
                const size_t h_off = static_cast<size_t>(m0) * K * 4u;
                const size_t i_off = combine ? static_cast<size_t>(m0) * d.HC * 4u : 0u;
                pass.bind_buffers({w.down.w, w.down.s, w.down.b, {h, h_off}, w.norm, a, rinv, {inj, i_off}});
                pass.set_bytes(d.eps, 8);
                dispatch_pass(pass, down, al_d, mr, qs_d);
                pass.barrier();
                pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, {h, h_off}, w.norm, rinv, {x, static_cast<size_t>(m0) * d.D * 2u}});
                dispatch_pass(pass, HC_UPV1 + static_cast<int>(mr - 1), al_u, mr, qs_u);
                if (m0 + mr < M) pass.barrier();
            }
            return;
        }
        if (M <= 8u) {
            if (y_inj == nil && w.down.is_q4_g64() && w.up.is_q4_g64() &&
                w.down.tile.valid() && w.up.tile.valid() &&
                pso[0][HC_DOWN_T288_C8] != nil && pso[0][HC_UP_T288_M8] != nil) {
                pass.bind_buffers({w.down.tile, h, w.norm, a, inj, rinv});
                pass.set_bytes(M, 6);
                pass.set_bytes(d.eps, 7);
                dispatch_pass(pass, combine ? HC_DOWN_T288_C8 : HC_DOWN_T288_F8, false, M);
                pass.barrier();
                pass.bind_buffers({w.up.tile, a, h, w.norm, rinv, x});
                pass.set_bytes(M, 6);
                dispatch_pass(pass, HC_UP_T288_M8, false, M);
                return;
            }
            pass.bind_buffers({h, w.norm, n});
            pass.set_bytes(d.eps, 3);
            if (y_inj != nil) pass.bind_buffers({y_inj, inj}, 4);
            dispatch_pass(pass, y_inj != nil ? HC_NORM_CI8 : HC_NORM_M8, false, M);
            pass.barrier();
            pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a, inj});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, combine ? HC_DOWN_C8 : HC_DOWN_F8, al_d, M, qs_d);
            pass.barrier();
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_M8, al_u, M, qs_u);
            return;
        }
        const bool small = hc_mm_small(tune, M);
        const uint32_t sk = small ? hc_split_k(shape, tune, M) : hc_split_k_t(shape, M);
        pass.bind_buffers({h, w.norm, w.down.w, w.down.s, w.down.b, n, rinv, inj});
        pass.set_bytes(d.eps, 8);
        if (y_inj != nil) pass.bind_buffers({y_inj}, 9);
        dispatch_pass(pass, y_inj != nil ? HC_NORM_CI : (combine ? HC_NORM_C : HC_NORM_F), false, M, qs_d);
        pass.barrier();
        pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a});
        pass.set_bytes(M, 5);
        pass.bind_buffers({part}, 6);
        dispatch_pass(pass, small ? HC_DOWN_MM_S : HC_DOWN_T, al_d, M, qs_d);
        pass.barrier();
        if (sk > 1u) {
            const uint32_t msk[2] = {M, sk};
            pass.bind_buffers({part, a});
            pass.set_bytes_raw(msk, sizeof(msk), 2);
            dispatch_pass(pass, HC_REDUCE, false, M);
            pass.barrier();
        }
        if (small) {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, h, w.norm, rinv, x});
            pass.set_bytes(M, 8);
            dispatch_pass(pass, HC_UP_MM_S, al_u, M, qs_u);
        } else {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_T, al_u, M, qs_u);
        }
    }
};

HyperConn::HyperConn() : impl_(std::make_unique<Impl>()) {}
HyperConn::~HyperConn() = default;

void HyperConn::init(id<MTLDevice> dev, const Dims& d) {
    Impl& I = *impl_;
    // Dynamic specializations and unavailable roles belong to this device and shape.
    I.dyn_pso.clear();
    I.small_max = 2u;
    I.small_block = HC_MAX_MR;
    I.d = d;
    I.dev = dev;
    I.shape = HcShape{d.D, d.HC, d.R};
    if (const char* e = std::getenv("MOMETAL_HC_SMALL_MAX")) I.small_max = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
    if (const char* e = std::getenv("MOMETAL_HC_SMALL_BLOCK"))
        I.small_block = std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(e, nullptr, 10)), 1u, HC_MAX_MR);
    std::string why;
    if (!hc_supported(I.shape, I.tune, &why)) throw std::invalid_argument("HyperConn::init: " + why);
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
        if (lib == nil) throw std::runtime_error("HyperConn::init: embedded tfc_hc_ple_m30.metallib unavailable");
        I.lib = lib;

        const uint32_t hc_cap = (d.HC <= 4u) ? 4u : 8u;
        const std::string hc_sfx = "_hc" + std::to_string(hc_cap);
        const uint32_t ni_full = (d.HC * d.D) / 1024u;
        const uint32_t ni_cap = (ni_full <= 8u) ? 8u : ((ni_full <= 16u) ? 16u : 32u);
        const uint32_t ni8 = d.D / 1024u;
        const uint32_t ni8_cap = (ni8 <= 2u) ? 2u : ((ni8 <= 4u) ? 4u : 8u);
        const uint32_t up_ks = std::min<uint32_t>(d.R / 64u, 8u);
        I.hc_cap = hc_cap;
        I.ni_cap = ni_cap;
        I.up_ks = up_ks;
        const std::vector<std::pair<uint32_t, uint32_t>> u32_dhc = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}};
        const std::vector<std::pair<uint32_t, uint32_t>> u32_all = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};
        const std::vector<std::pair<uint32_t, uint32_t>> u32_red = {{mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};

        // Alignment-independent kernels
        id<MTLComputePipelineState> p_tile     = hc_tfc_pipeline(dev, lib, "tfc_hc_tile", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_inject   = hc_tfc_pipeline(dev, lib, "tfc_hc_inject", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_reduce   = hc_tfc_pipeline(dev, lib, "tfc_hc_reduce", u32_red, {}, 0u);
        id<MTLComputePipelineState> p_norm_c   = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_c_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_f   = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_f_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_ci  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_m8  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_m8_ni" + std::to_string(ni8_cap), u32_dhc, {}, 0x2u);
        id<MTLComputePipelineState> p_norm_ci8 = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci8_ni" + std::to_string(ni8_cap), u32_dhc, {}, 0x2u);
        id<MTLComputePipelineState> p_down_t288_c8 = nil, p_down_t288_f8 = nil, p_up_t288_m8 = nil;
        if (d.HC <= 4u && d.R == 256u && (d.D % 256u) == 0u) {
            p_down_t288_c8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t288_f8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t288_m8   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t288_m8_ks4" + hc_sfx, u32_all, {}, 0x9u);
            if ([p_down_t288_c8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t288_f8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t288_m8 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t288_c8 = nil; p_down_t288_f8 = nil; p_up_t288_m8 = nil;
            }
        }

        for (int al = 0; al < 2; ++al) {
            const bool a16 = (al == 1);
            const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, a16}};
            I.pso[al][HC_TILE]     = p_tile;
            I.pso[al][HC_INJECT]   = p_inject;
            I.pso[al][HC_REDUCE]   = p_reduce;
            I.pso[al][HC_NORM_C]   = p_norm_c;
            I.pso[al][HC_NORM_F]   = p_norm_f;
            I.pso[al][HC_NORM_CI]  = p_norm_ci;
            I.pso[al][HC_NORM_M8]  = p_norm_m8;
            I.pso[al][HC_NORM_CI8] = p_norm_ci8;
            for (uint32_t mr = 1u; mr <= 4u; ++mr) {
                I.pso[al][HC_DOWNV_C1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_c" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_DOWNV_F1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_f" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_UPV1     + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_upv_m" + std::to_string(mr) + hc_sfx, u32_all, b_al, 0x7u);
            }
            I.pso[al][HC_DOWN_MM_S] = hc_tfc_pipeline(dev, lib, "tfc_hc_down_mm_s", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_MM_S]   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_mm_s" + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T]    = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_T]      = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_C8]   = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}}, 0x7u);
            I.pso[al][HC_DOWN_F8]      = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, false}}, 0x7u);
            I.pso[al][HC_UP_M8]        = hc_tfc_pipeline(dev, lib, "tfc_hc_up_m8_ks" + std::to_string(up_ks) + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T288_C8] = p_down_t288_c8;
            I.pso[al][HC_DOWN_T288_F8] = p_down_t288_f8;
            I.pso[al][HC_UP_T288_M8]   = p_up_t288_m8;
        }
    }
    for (int al = 0; al < 2; ++al)
        for (int r = 0; r < HC_COUNT; ++r) {
            // Tile288 is optional as a set and was checked above.
            if (r >= HC_DOWN_T288_C8 && r <= HC_UP_T288_M8) continue;
            const HcGrid g = hc_grid(r, I.shape, I.tune, 1);
            if (!hc_fits(r, al != 0, 0u, [I.pso[al][r] maxTotalThreadsPerThreadgroup], g.threads))
                I.pso[al][r] = nil;
        }
    const size_t rows = std::max<uint32_t>(d.max_rows, 1u);
    const MTLResourceOptions opt = MTLResourceStorageModePrivate;
    I.a = [dev newBufferWithLength:rows * d.R * sizeof(float) options:opt];
    I.rinv = [dev newBufferWithLength:rows * d.HC * sizeof(float) options:opt];
    I.n = [dev newBufferWithLength:rows * d.HC * d.D * 2u options:opt];
    size_t part_floats = 1;
    for (uint32_t M = I.small_max + 1; M <= d.max_rows; ++M)
        part_floats = std::max<size_t>(part_floats, size_t(std::max(hc_split_k(I.shape, I.tune, M), hc_split_k_t(I.shape, M))) * M * d.R);
    I.part = [dev newBufferWithLength:part_floats * sizeof(float) options:opt];
    I.inj_dummy = [dev newBufferWithLength:16 options:opt];
    if (I.a == nil || I.rinv == nil || I.n == nil || I.part == nil || I.inj_dummy == nil)
        throw std::runtime_error("HyperConn::init: scratch allocation failed");
}

void HyperConn::encode_tile(id<MTLComputeCommandEncoder> enc, id e, id h, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_tile: M above Dims::max_rows");
    bind_buffers(enc, {e, h});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:2];
    I.dispatch(enc, HC_TILE, false, M);
}

void HyperConn::encode_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, id inject, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
}

void HyperConn::encode_inject(id<MTLComputeCommandEncoder> enc, id h, id y, id inject, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject: M above Dims::max_rows");
    bind_buffers(enc, {h, y, inject});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
    I.dispatch(enc, HC_INJECT, false, M);
}

void HyperConn::encode_inject_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id y, id x, id inject, uint32_t M) {
    Impl& I = *impl_;
    if (M <= I.small_max) {
        encode_inject(enc, h, y, inject, M);
        Impl::barrier(enc);
        I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
        return;
    }
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject_mix: M above Dims::max_rows");
    I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true, (id<MTLBuffer>)y);
}

void HyperConn::encode_final(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, nil, M, false);
}

}  // namespace q4m
