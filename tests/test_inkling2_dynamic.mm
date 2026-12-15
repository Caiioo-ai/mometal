// Synthetic GPU + End-to-End parity suite for Inkling-2 dynamic quantization,
// dual native/oMLX checkpoint loading, M5 Metal 4.0 NAX MoE/dense prefill,
// and hot RAM snapshot / rewind_to invariants.
//
// Zero external model weights required (< 20 MB peak VRAM, runs in ~2-3s).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/metal_bind.hpp"
#include "core/metal_ctx.hpp"
#include "core/quant_spec.hpp"
#include "models/inkling2/inkling2.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void pass_check(const std::string& name) {
    ++g_pass;
    std::printf("[PASS] %s\n", name.c_str());
}

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fail;                                                                           \
            return false;                                                                       \
        }                                                                                       \
    } while (0)

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2u);
    return u;
}

inline float f16_to_f32(uint16_t u) noexcept {
    _Float16 h = 0;
    std::memcpy(&h, &u, 2u);
    return static_cast<float>(h);
}

inline double sigmoid_f64(double x) noexcept {
    if (x <= -80.0) return 0.0;
    if (x >= 80.0) return 1.0;
    return 1.0 / (1.0 + std::exp(-x));
}

inline double softcap_swiglu_f64(double g, double u, double gcap, double ucap) noexcept {
    return (gcap * std::tanh(g / gcap)) * sigmoid_f64(g) * (ucap * std::tanh(u / ucap));
}

struct DynHostMat {
    uint32_t experts = 0u;
    uint32_t N = 0u, K = 0u;
    mi::QuantSpec spec = mi::QuantSpec::q4_g64();
    std::vector<uint8_t>  W;
    std::vector<uint16_t> S;
    std::vector<uint16_t> B;
    std::vector<double>   W_f64;
};

DynHostMat make_dyn_mat(uint32_t experts, uint32_t N, uint32_t K, const mi::QuantSpec& spec,
                        uint64_t seed, bool tiny_scales = false) {
    DynHostMat m;
    m.experts = experts;
    m.N = N;
    m.K = K;
    m.spec = spec;
    const uint32_t total_rows = (experts > 0u ? experts : 1u) * N;
    const size_t rb = spec.row_bytes(K);
    const size_t ng = spec.groups(K);
    m.W.assign(static_cast<size_t>(total_rows) * rb, 0u);
    m.S.assign(static_cast<size_t>(total_rows) * ng, 0u);
    m.B.assign(static_cast<size_t>(total_rows) * ng, 0u);
    m.W_f64.assign(static_cast<size_t>(total_rows) * K, 0.0);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    if (spec.is_bf16()) {
        for (uint32_t r = 0u; r < total_rows; ++r) {
            uint8_t* rp = m.W.data() + static_cast<size_t>(r) * rb;
            for (uint32_t k = 0u; k < K; ++k) {
                const uint16_t bf = f32_to_bf16(0.35f * udist(rng));
                std::memcpy(rp + static_cast<size_t>(k) * 2u, &bf, 2u);
                m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(bf16_to_f32(bf));
            }
        }
        return m;
    }
    if (spec.is_f16()) {
        for (uint32_t r = 0u; r < total_rows; ++r) {
            uint8_t* rp = m.W.data() + static_cast<size_t>(r) * rb;
            for (uint32_t k = 0u; k < K; ++k) {
                const uint16_t hf = f32_to_f16(0.35f * udist(rng));
                std::memcpy(rp + static_cast<size_t>(k) * 2u, &hf, 2u);
                m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(f16_to_f32(hf));
            }
        }
        return m;
    }

    const uint32_t max_q = (1u << spec.bits) - 1u;
    std::uniform_int_distribution<uint32_t> qdist(0u, max_q);
    std::vector<uint8_t> codes(K);
    std::vector<float> row_f32(K);
    const float q_half = 0.5f * static_cast<float>(max_q);

    for (uint32_t r = 0u; r < total_rows; ++r) {
        for (uint32_t g = 0u; g < ng; ++g) {
            float sc = 0.0f, bi = 0.0f;
            if (tiny_scales) {
                sc = 2.0e-5f + 1.0e-5f * static_cast<float>(r % 3u);
                bi = -q_half * sc + 1.0e-5f * udist(rng);
            } else {
                const float base_sc = 0.4f / static_cast<float>(max_q);
                sc = base_sc * (0.5f + 0.5f * static_cast<float>((r + g) % 4u));
                bi = -q_half * sc + 0.02f * udist(rng);
            }
            m.S[static_cast<size_t>(r) * ng + g] = f32_to_bf16(sc);
            m.B[static_cast<size_t>(r) * ng + g] = f32_to_bf16(bi);
        }
        for (uint32_t k = 0u; k < K; ++k) codes[k] = static_cast<uint8_t>(qdist(rng));
        mi::pack_mlx_affine_codes_u8(codes.data(), K, spec.bits, m.W.data() + static_cast<size_t>(r) * rb);
        mi::dequant_mlx_row_f32(m.W.data() + static_cast<size_t>(r) * rb,
                                m.S.data() + static_cast<size_t>(r) * ng,
                                m.B.data() + static_cast<size_t>(r) * ng,
                                K, spec, row_f32.data());
        for (uint32_t k = 0u; k < K; ++k) {
            m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(row_f32[k]);
        }
    }
    return m;
}

std::vector<mi::QuantSpec> all_test_specs() {
    std::vector<mi::QuantSpec> out;
    for (uint8_t bits : {uint8_t(3), uint8_t(4), uint8_t(5), uint8_t(6), uint8_t(8)}) {
        for (uint16_t gs : {uint16_t(32), uint16_t(64), uint16_t(128)}) {
            out.push_back(mi::QuantSpec{bits, gs, 0u});
        }
    }
    out.push_back(mi::QuantSpec::bf16());
    out.push_back(mi::QuantSpec::f16());
    return out;
}

struct InkEmbedParamsHost { uint32_t M, D; float eps; uint32_t V; };
struct InkQmmParamsHost   { uint32_t M, N, K, add_residual; };
struct MoeParamsHost      { uint32_t M, D, I, K_top; float gate_cap, up_cap; uint32_t use_act_quant; };
struct MoeGroupParamsHost { uint32_t total_slots, E; };

id<MTLBuffer> alloc_padded(id<MTLDevice> dev, const void* data, size_t nbytes, size_t pad) {
    const size_t total = std::max<size_t>(16u, nbytes + pad);
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    std::memset([b contents], 0, total);
    if (nbytes > 0u) std::memcpy(static_cast<uint8_t*>([b contents]) + pad, data, nbytes);
    return b;
}

// ---------------------------------------------------------------------------
// 1. Dynamic Embedding + RMSNorm across all 17 schemes (aligned & unaligned)
// ---------------------------------------------------------------------------
bool test_embed_dyn_norm(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    constexpr uint32_t V = 48u, M = 4u, D = 256u;
    constexpr float eps = 1e-6f;
    const int ids[M] = {0, 7, 47, 19};

    std::mt19937_64 rng(0xE11B001ull);
    std::uniform_real_distribution<float> dist(0.5f, 1.5f);
    std::vector<uint16_t> norm_bf(D);
    for (uint32_t i = 0u; i < D; ++i) norm_bf[i] = f32_to_bf16(dist(rng));

    id<MTLBuffer> b_norm = alloc_padded(dev, norm_bf.data(), D * 2u, 2u);
    id<MTLBuffer> b_ids  = alloc_padded(dev, ids, sizeof(ids), 0u);
    id<MTLBuffer> b_out  = [dev newBufferWithLength:M * D * sizeof(float) options:MTLResourceStorageModeShared];

    double worst = 0.0;
    for (const mi::QuantSpec& sp : all_test_specs()) {
        const DynHostMat mat = make_dyn_mat(0u, V, D, sp, 0x1000ull + sp.scheme_code());
        for (size_t pad : {size_t(0u), size_t(6u)}) {
            const bool a16 = (pad == 0u) && ((sp.row_bytes(D) & 15u) == 0u);
            id<MTLBuffer> bw = alloc_padded(dev, mat.W.data(), mat.W.size(), pad);
            id<MTLBuffer> bs = sp.is_unquantized() ? bw : alloc_padded(dev, mat.S.data(), mat.S.size() * 2u, pad ? 2u : 0u);
            id<MTLBuffer> bb = sp.is_unquantized() ? bw : alloc_padded(dev, mat.B.data(), mat.B.size() * 2u, pad ? 2u : 0u);
            const size_t sb_off = sp.is_unquantized() ? pad : (pad ? 2u : 0u);

            id pso = ctx.pipeline_u32_constants("inkling2", "inkling_embed_dyn_norm", "",
                                                {{3u, sp.scheme_code()}}, {{4u, a16}});
            InkEmbedParamsHost ep{M, D, eps, V};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                [enc setBuffer:bw offset:pad atIndex:0];
                [enc setBuffer:bs offset:sb_off atIndex:1];
                [enc setBuffer:bb offset:sb_off atIndex:2];
                [enc setBuffer:b_norm offset:2u atIndex:3];
                [enc setBuffer:b_ids offset:0 atIndex:4];
                [enc setBuffer:b_out offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.error == nil, "embed_dyn_norm cb error");
            }
            const float* got = static_cast<const float*>([b_out contents]);
            for (uint32_t m = 0u; m < M; ++m) {
                const uint32_t tok = static_cast<uint32_t>(ids[m]);
                double sq = 0.0;
                for (uint32_t k = 0u; k < D; ++k) {
                    const double v = mat.W_f64[size_t(tok) * D + k];
                    sq += v * v;
                }
                const double inv_rms = 1.0 / std::sqrt(sq / double(D) + double(eps));
                for (uint32_t k = 0u; k < D; ++k) {
                    const double ref = mat.W_f64[size_t(tok) * D + k] * inv_rms * double(bf16_to_f32(norm_bf[k]));
                    worst = std::max(worst, std::abs(double(got[m * D + k]) - ref));
                }
            }
        }
    }
    CHECK(worst < 1e-4, "embed_dyn_norm worst=%.3e >= 1e-4", worst);
    std::printf("  embed_dyn_norm (17 schemes x aligned/unaligned): max_abs_err=%.2e\n", worst);
    pass_check("inkling2_embed_dyn_norm_all_17_schemes");
    return true;
}

// ---------------------------------------------------------------------------
// 2. Dynamic Dense Linear (f32, m8, tiled, M4 NAX) + F32 Router across all 17 schemes
// ---------------------------------------------------------------------------
bool test_dense_dyn_and_f32_router(mi::MetalContext& ctx, bool has_m4) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    std::mt19937_64 rng(0xD3A5E01ull);
    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);

    struct Case { uint32_t M, N, K; const char* tag; };
    const std::vector<Case> cases = {
        {1u,  24u, 256u, "f32_sink24"},
        {5u,  32u, 256u, "m8_dyn32"},
        {35u, 72u, 256u, "tiled_72"},
        {65u, 72u, 256u, "m4_72"},
    };

    double worst_m3 = 0.0;
    double worst_m4 = 0.0;

    for (const mi::QuantSpec& sp : all_test_specs()) {
        for (const Case& tc : cases) {
            if (std::string(tc.tag) == "m4_72" && !has_m4) continue;
            const bool tiny = (sp.bits == 8u && !sp.is_unquantized());
            const DynHostMat mat = make_dyn_mat(0u, tc.N, tc.K, sp, 0x2000ull + sp.scheme_code() * 31u + tc.M, tiny);

            std::vector<float> X(size_t(tc.M) * tc.K);
            std::vector<float> Y_init(size_t(tc.M) * tc.N);
            for (auto& v : X) v = xdist(rng);
            for (auto& v : Y_init) v = 0.25f * xdist(rng);

            const bool add_res = (tc.M == 5u || tc.M == 65u);
            const size_t pad = (tc.M == 35u) ? 6u : 0u;
            const bool a16 = (pad == 0u) && ((sp.row_bytes(tc.K) & 15u) == 0u);

            id<MTLBuffer> bw = alloc_padded(dev, mat.W.data(), mat.W.size(), pad);
            id<MTLBuffer> bs = sp.is_unquantized() ? bw : alloc_padded(dev, mat.S.data(), mat.S.size() * 2u, pad ? 2u : 0u);
            id<MTLBuffer> bb = sp.is_unquantized() ? bw : alloc_padded(dev, mat.B.data(), mat.B.size() * 2u, pad ? 2u : 0u);
            const size_t sb_off = sp.is_unquantized() ? pad : (pad ? 2u : 0u);
            id<MTLBuffer> bx = alloc_padded(dev, X.data(), X.size() * sizeof(float), 0u);
            id<MTLBuffer> by = alloc_padded(dev, Y_init.data(), Y_init.size() * sizeof(float), 0u);
            id<MTLBuffer> bxf16 = [dev newBufferWithLength:X.size() * sizeof(uint16_t) options:MTLResourceStorageModeShared];

            InkQmmParamsHost qp{tc.M, tc.N, tc.K, add_res ? 1u : 0u};

            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (tc.M == 65u) {
                    id pso_cast = ctx.pipeline("inkling2", "inkling_f32_to_f16");
                    uint32_t cnt = tc.M * tc.K;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_cast];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bxf16 offset:0 atIndex:1];
                    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    id pso = ctx.pipeline_u32_constants("m4_matmul", "qmm_dyn_tiled_f16x_m4", "",
                                                        {{mi::fc::FC_QUANT_SCHEME, sp.scheme_code()}},
                                                        {{30u, a16}});
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                    [enc setBuffer:bw offset:pad atIndex:0];
                    [enc setBuffer:bs offset:sb_off atIndex:1];
                    [enc setBuffer:bb offset:sb_off atIndex:2];
                    [enc setBuffer:bxf16 offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(tc.N, 64u), ceil_div(tc.M, 64u), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    const char* fn = (tc.M == 1u) ? "inkling_qmm_dyn_f32"
                                   : (tc.M <= 8u) ? "inkling_qmm_dyn_m8"
                                                  : "inkling_qmm_dyn_tiled";
                    id pso = ctx.pipeline_u32_constants("inkling2", fn, "",
                                                        {{3u, sp.scheme_code()}}, {{4u, a16}});
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                    [enc setBuffer:bw offset:pad atIndex:0];
                    [enc setBuffer:bs offset:sb_off atIndex:1];
                    [enc setBuffer:bb offset:sb_off atIndex:2];
                    [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    if (tc.M == 1u) {
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(tc.N, 16u), tc.M, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    } else if (tc.M <= 8u) {
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(tc.N, 32u), ceil_div(tc.M, 8u), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(tc.N, 32u), ceil_div(tc.M, 32u), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.error == nil, "dense %s (%s) cb error", tc.tag, sp.describe().c_str());
            }

            const float* got = static_cast<const float*>([by contents]);
            double case_err = 0.0;
            for (uint32_t m = 0u; m < tc.M; ++m) {
                for (uint32_t n = 0u; n < tc.N; ++n) {
                    double acc = add_res ? double(Y_init[size_t(m) * tc.N + n]) : 0.0;
                    for (uint32_t k = 0u; k < tc.K; ++k) {
                        acc += double(X[size_t(m) * tc.K + k]) * mat.W_f64[size_t(n) * tc.K + k];
                    }
                    case_err = std::max(case_err, std::abs(double(got[size_t(m) * tc.N + n]) - acc));
                }
            }
            if (tc.M == 65u) worst_m4 = std::max(worst_m4, case_err);
            else             worst_m3 = std::max(worst_m3, case_err);
            CHECK(case_err < 1.5e-2, "dense %s (%s) err=%.3e", tc.tag, sp.describe().c_str(), case_err);
        }
    }

    // Verify F32 router path (FC_INK_W_F32 = true) at M=1, M=5, M=35.
    double worst_f32w = 0.0;
    for (uint32_t M : {1u, 5u, 35u}) {
        constexpr uint32_t N = 128u, K = 256u;
        std::vector<float> W(size_t(N) * K), X(size_t(M) * K);
        for (auto& v : W) v = 0.25f * xdist(rng);
        for (auto& v : X) v = xdist(rng);
        id<MTLBuffer> bw = alloc_padded(dev, W.data(), W.size() * sizeof(float), 4u);
        id<MTLBuffer> bx = alloc_padded(dev, X.data(), X.size() * sizeof(float), 0u);
        id<MTLBuffer> by = [dev newBufferWithLength:size_t(M) * N * sizeof(float) options:MTLResourceStorageModeShared];
        const char* fn = (M == 1u) ? "inkling_qmm_bf16_f32" : (M <= 8u) ? "inkling_qmm_bf16_m8" : "inkling_qmm_bf16_tiled";
        id pso = ctx.pipeline_u32_constants("inkling2", fn, "f32w", {}, {{5u, true}});
        InkQmmParamsHost qp{M, N, K, 0u};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            [enc setBuffer:bw offset:4u atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            if (M == 1u)      [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 16u), M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            else if (M <= 8u) [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else              [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 32u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.error == nil, "f32 router cb error");
        }
        const float* got = static_cast<const float*>([by contents]);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += double(X[size_t(m) * K + k]) * double(W[size_t(n) * K + k]);
                worst_f32w = std::max(worst_f32w, std::abs(double(got[size_t(m) * N + n]) - acc));
            }
        }
    }
    CHECK(worst_f32w < 5e-3, "f32 router worst=%.3e", worst_f32w);
    std::printf("  dense_dyn (17 schemes): m3_err=%.2e m4_nax_err=%.2e f32_router_err=%.2e\n",
                worst_m3, worst_m4, worst_f32w);
    pass_check("inkling2_dense_dyn_and_f32_router_all_17_schemes");
    return true;
}

// ---------------------------------------------------------------------------
// 3. Dynamic MoE (decode M=2, grouped M3 M=12, M5 Metal 4 NAX M=36) across all 17 schemes
// ---------------------------------------------------------------------------
bool test_moe_dyn_and_m4_nax(mi::MetalContext& ctx, bool has_m4) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    std::mt19937_64 rng(0x40E001ull);
    std::uniform_real_distribution<float> xdist(-0.4f, 0.4f);

    constexpr uint32_t E = 6u, K_top = 2u, D = 128u, I = 128u;
    constexpr float gate_cap = 4.0f, up_cap = 25.0f;

    id pso_sort = ctx.pipeline("inkling2", "inkling_moe_group_sort");
    id pso_red  = ctx.pipeline("inkling2", "inkling_moe_reduce_slots");

    double worst_dec = 0.0, worst_grp = 0.0, worst_m4 = 0.0;

    for (const mi::QuantSpec& sp : all_test_specs()) {
        // Use mixed schemes between w13 and w2 on affine tests to prove full independence.
        const mi::QuantSpec sp2 = sp.is_unquantized() ? sp : mi::QuantSpec{sp.bits == 3u ? uint8_t(6u) : sp.bits, sp.group_size, 0u};
        const DynHostMat w13 = make_dyn_mat(E, 2u * I, D, sp,  0x5000ull + sp.scheme_code());
        const DynHostMat w2  = make_dyn_mat(E, D,      I, sp2, 0x6000ull + sp2.scheme_code());

        const size_t pad = (sp.bits == 5u) ? 4u : 0u;
        const bool a16_13 = (pad == 0u) && ((sp.row_bytes(D) & 15u) == 0u);
        const bool a16_2  = (pad == 0u) && ((sp2.row_bytes(I) & 15u) == 0u);

        id<MTLBuffer> bw13 = alloc_padded(dev, w13.W.data(), w13.W.size(), pad);
        id<MTLBuffer> bs13 = sp.is_unquantized() ? bw13 : alloc_padded(dev, w13.S.data(), w13.S.size() * 2u, pad ? 2u : 0u);
        id<MTLBuffer> bb13 = sp.is_unquantized() ? bw13 : alloc_padded(dev, w13.B.data(), w13.B.size() * 2u, pad ? 2u : 0u);
        const size_t sb13_off = sp.is_unquantized() ? pad : (pad ? 2u : 0u);

        id<MTLBuffer> bw2 = alloc_padded(dev, w2.W.data(), w2.W.size(), pad);
        id<MTLBuffer> bs2 = sp2.is_unquantized() ? bw2 : alloc_padded(dev, w2.S.data(), w2.S.size() * 2u, pad ? 2u : 0u);
        id<MTLBuffer> bb2 = sp2.is_unquantized() ? bw2 : alloc_padded(dev, w2.B.data(), w2.B.size() * 2u, pad ? 2u : 0u);
        const size_t sb2_off = sp2.is_unquantized() ? pad : (pad ? 2u : 0u);

        for (int mode = 0; mode < 3; ++mode) {
            if (mode == 2 && !has_m4) continue;
            // mode 0: decode (M=2), mode 1: M3 grouped (M=12), mode 2: M4 NAX (M=36, forces expert0 > 32 tokens!)
            const uint32_t M = (mode == 0) ? 2u : ((mode == 1) ? 12u : 36u);
            std::vector<float> X(size_t(M) * D);
            for (auto& v : X) v = xdist(rng);
            std::vector<uint32_t> top_idx(size_t(M) * K_top);
            std::vector<float>    top_w(size_t(M) * K_top);
            for (uint32_t m = 0u; m < M; ++m) {
                // Force expert 0 on every token in mode==2 so its cnt == 36 > BM(32), testing multi-tile loop!
                top_idx[m * K_top + 0u] = (mode == 2) ? 0u : (m % E);
                top_idx[m * K_top + 1u] = (mode == 2) ? (1u + (m % (E - 1u))) : ((m + 2u) % E);
                top_w[m * K_top + 0u] = 4.8f;
                top_w[m * K_top + 1u] = 3.2f;
            }

            id<MTLBuffer> bx     = alloc_padded(dev, X.data(), X.size() * sizeof(float), 0u);
            id<MTLBuffer> btidx  = alloc_padded(dev, top_idx.data(), top_idx.size() * sizeof(uint32_t), 0u);
            id<MTLBuffer> btw    = alloc_padded(dev, top_w.data(), top_w.size() * sizeof(float), 0u);
            id<MTLBuffer> bmid   = [dev newBufferWithLength:size_t(M) * K_top * I * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bcnt   = [dev newBufferWithLength:size_t(E) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> boff   = [dev newBufferWithLength:size_t(E) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsort  = [dev newBufferWithLength:size_t(M) * K_top * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bslot  = [dev newBufferWithLength:size_t(M) * K_top * D * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bout   = [dev newBufferWithLength:size_t(M) * D * sizeof(float) options:MTLResourceStorageModeShared];

            MoeParamsHost mp{M, D, I, K_top, gate_cap, up_cap, 0u};
            MoeGroupParamsHost gp{M * K_top, E};

            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (mode == 0) {
                    id p13 = ctx.pipeline_u32_constants("inkling2", "inkling_moe_w13_dyn", "",
                                                        {{3u, sp.scheme_code()}}, {{4u, a16_13}});
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)p13];
                    [enc setBuffer:bw13 offset:pad atIndex:0];
                    [enc setBuffer:bs13 offset:sb13_off atIndex:1];
                    [enc setBuffer:bb13 offset:sb13_off atIndex:2];
                    [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:btidx offset:0 atIndex:4];
                    [enc setBuffer:bmid offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I, 16u), M * K_top, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    id p2 = ctx.pipeline_u32_constants("inkling2", "inkling_moe_w2_dyn", "",
                                                       {{3u, sp2.scheme_code()}}, {{4u, a16_2}});
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)p2];
                    [enc setBuffer:bw2 offset:pad atIndex:0];
                    [enc setBuffer:bs2 offset:sb2_off atIndex:1];
                    [enc setBuffer:bb2 offset:sb2_off atIndex:2];
                    [enc setBuffer:bmid offset:0 atIndex:3];
                    [enc setBuffer:btidx offset:0 atIndex:4];
                    [enc setBuffer:btw offset:0 atIndex:5];
                    [enc setBuffer:bout offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 16u), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sort];
                    [enc setBuffer:btidx offset:0 atIndex:0];
                    [enc setBuffer:bcnt offset:0 atIndex:1];
                    [enc setBuffer:boff offset:0 atIndex:2];
                    [enc setBuffer:bsort offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (mode == 1) {
                        id p13 = ctx.pipeline_u32_constants("inkling2", "inkling_moe_w13_dyn_grouped", "",
                                                            {{3u, sp.scheme_code()}}, {{4u, a16_13}});
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)p13];
                        [enc setBuffer:bw13 offset:pad atIndex:0];
                        [enc setBuffer:bs13 offset:sb13_off atIndex:1];
                        [enc setBuffer:bb13 offset:sb13_off atIndex:2];
                        [enc setBuffer:bx offset:0 atIndex:3];
                        [enc setBuffer:bcnt offset:0 atIndex:4];
                        [enc setBuffer:boff offset:0 atIndex:5];
                        [enc setBuffer:bsort offset:0 atIndex:6];
                        [enc setBuffer:bmid offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * I, 32u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id p13 = ctx.pipeline_u32_constants("m4_matmul", "m4_ink_moe_w13_dyn", "",
                                                            {{mi::fc::FC_QUANT_SCHEME, sp.scheme_code()}},
                                                            {{mi::fc::FC_ALIGNED16, a16_13}});
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)p13];
                        [enc setBuffer:bw13 offset:pad atIndex:0];
                        [enc setBuffer:bs13 offset:sb13_off atIndex:1];
                        [enc setBuffer:bb13 offset:sb13_off atIndex:2];
                        [enc setBuffer:bx offset:0 atIndex:3];
                        [enc setBuffer:bcnt offset:0 atIndex:4];
                        [enc setBuffer:boff offset:0 atIndex:5];
                        [enc setBuffer:bsort offset:0 atIndex:6];
                        [enc setBuffer:bmid offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * I, 64u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (mode == 1) {
                        id p2 = ctx.pipeline_u32_constants("inkling2", "inkling_moe_w2_dyn_grouped", "",
                                                           {{3u, sp2.scheme_code()}}, {{4u, a16_2}});
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)p2];
                        [enc setBuffer:bw2 offset:pad atIndex:0];
                        [enc setBuffer:bs2 offset:sb2_off atIndex:1];
                        [enc setBuffer:bb2 offset:sb2_off atIndex:2];
                        [enc setBuffer:bmid offset:0 atIndex:3];
                        [enc setBuffer:btw offset:0 atIndex:4];
                        [enc setBuffer:bcnt offset:0 atIndex:5];
                        [enc setBuffer:boff offset:0 atIndex:6];
                        [enc setBuffer:bsort offset:0 atIndex:7];
                        [enc setBuffer:bslot offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id p2 = ctx.pipeline_u32_constants("m4_matmul", "m4_ink_moe_w2_dyn", "",
                                                           {{mi::fc::FC_QUANT_SCHEME, sp2.scheme_code()}},
                                                           {{mi::fc::FC_ALIGNED16, a16_2}});
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)p2];
                        [enc setBuffer:bw2 offset:pad atIndex:0];
                        [enc setBuffer:bs2 offset:sb2_off atIndex:1];
                        [enc setBuffer:bb2 offset:sb2_off atIndex:2];
                        [enc setBuffer:bmid offset:0 atIndex:3];
                        [enc setBuffer:btw offset:0 atIndex:4];
                        [enc setBuffer:bcnt offset:0 atIndex:5];
                        [enc setBuffer:boff offset:0 atIndex:6];
                        [enc setBuffer:bsort offset:0 atIndex:7];
                        [enc setBuffer:bslot offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 64u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_red];
                    [enc setBuffer:bslot offset:0 atIndex:0];
                    [enc setBuffer:bout offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.error == nil, "moe mode=%d (%s) cb error", mode, sp.describe().c_str());
            }

            // FP64 CPU reference
            const float* got = static_cast<const float*>([bout contents]);
            double mode_err = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<double> out_ref(D, 0.0);
                for (uint32_t k = 0u; k < K_top; ++k) {
                    const uint32_t slot = m * K_top + k;
                    const uint32_t e = top_idx[slot];
                    const double rw = double(top_w[slot]);
                    std::vector<double> mid(I, 0.0);
                    for (uint32_t j = 0u; j < I; ++j) {
                        const size_t rg = (size_t(e) * (2u * I) + 2u * j) * D;
                        const size_t ru = rg + D;
                        double g = 0.0, u = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) {
                            const double xv = double(X[size_t(m) * D + d]);
                            g += xv * w13.W_f64[rg + d];
                            u += xv * w13.W_f64[ru + d];
                        }
                        mid[j] = softcap_swiglu_f64(g, u, gate_cap, up_cap);
                    }
                    for (uint32_t d = 0u; d < D; ++d) {
                        const size_t ro = (size_t(e) * D + d) * I;
                        double acc = 0.0;
                        for (uint32_t j = 0u; j < I; ++j) acc += mid[j] * w2.W_f64[ro + j];
                        out_ref[d] += acc * rw;
                    }
                }
                for (uint32_t d = 0u; d < D; ++d) {
                    mode_err = std::max(mode_err, std::abs(double(got[size_t(m) * D + d]) - out_ref[d]));
                }
            }
            if (mode == 0) worst_dec = std::max(worst_dec, mode_err);
            else if (mode == 1) worst_grp = std::max(worst_grp, mode_err);
            else worst_m4 = std::max(worst_m4, mode_err);
            CHECK(mode_err < 3e-2, "moe mode=%d (%s) err=%.3e", mode, sp.describe().c_str(), mode_err);
        }
    }
    std::printf("  moe_dyn (17 schemes): dec_err=%.2e grp_err=%.2e m4_nax_err=%.2e\n",
                worst_dec, worst_grp, worst_m4);
    pass_check("inkling2_moe_dyn_decode_grouped_and_m4_nax");
    return true;
}

// ---------------------------------------------------------------------------
// 4. End-to-End Synthetic Inkling2Model: Native vs oMLX parity + M4 NAX parity +
//    Hot RAM Snapshots (6 slots) + rewind_to exact-snapshot guard
// ---------------------------------------------------------------------------
struct StWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    void add_raw(const std::string& name, const std::string& dtype,
                 std::vector<int64_t> shape, const void* ptr, size_t nbytes) {
        Entry e{name, dtype, std::move(shape), std::vector<uint8_t>(nbytes)};
        if (nbytes > 0u) std::memcpy(e.bytes.data(), ptr, nbytes);
        entries.push_back(std::move(e));
    }
    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        add_raw(name, "F32", std::move(shape), v.data(), v.size() * sizeof(float));
    }
    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& v) {
        add_raw(name, "BF16", std::move(shape), v.data(), v.size() * sizeof(uint16_t));
    }
    void add_u8(const std::string& name, std::vector<int64_t> shape, const std::vector<uint8_t>& v) {
        add_raw(name, "U8", std::move(shape), v.data(), v.size());
    }
    void add_u32_bytes(const std::string& name, std::vector<int64_t> shape, const std::vector<uint8_t>& v) {
        add_raw(name, "U32", std::move(shape), v.data(), v.size());
    }

    void write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << "{";
        size_t off = 0u;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i > 0u) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j > 0u) hdr << ",";
                hdr << e.shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
            off += e.bytes.size();
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hstr.size());
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        for (const auto& e : entries) {
            if (!e.bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
            }
        }
    }
};

// Quantizes a 2D/3D BF16 matrix into MLX affine (q8_g64) losslessly enough for parity verification.
void quantize_bf16_to_mlx(const std::vector<uint16_t>& bf, uint32_t rows, uint32_t K,
                          uint8_t bits, uint16_t gs,
                          std::vector<uint8_t>& out_w, std::vector<uint16_t>& out_s, std::vector<uint16_t>& out_b) {
    const mi::QuantSpec sp{bits, gs, 0u};
    const size_t rb = sp.row_bytes(K);
    const size_t ng = sp.groups(K);
    const float qmax = static_cast<float>((1u << bits) - 1u);
    out_w.assign(size_t(rows) * rb, 0u);
    out_s.assign(size_t(rows) * ng, 0u);
    out_b.assign(size_t(rows) * ng, 0u);
    std::vector<uint8_t> codes(K);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < ng; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (uint32_t i = 0u; i < gs; ++i) {
                const float v = bf16_to_f32(bf[size_t(r) * K + g * gs + i]);
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            const float sc = std::max((mx - mn) / qmax, 1e-6f);
            const uint16_t s_bf = f32_to_bf16(sc);
            const uint16_t b_bf = f32_to_bf16(mn);
            const float sf = bf16_to_f32(s_bf), bf_v = bf16_to_f32(b_bf);
            out_s[size_t(r) * ng + g] = s_bf;
            out_b[size_t(r) * ng + g] = b_bf;
            for (uint32_t i = 0u; i < gs; ++i) {
                const float v = bf16_to_f32(bf[size_t(r) * K + g * gs + i]);
                const int q = std::clamp(static_cast<int>(std::lround((v - bf_v) / sf)), 0, static_cast<int>(qmax));
                codes[g * gs + i] = static_cast<uint8_t>(q);
            }
        }
        mi::pack_mlx_affine_codes_u8(codes.data(), K, bits, out_w.data() + size_t(r) * rb);
    }
}

bool test_e2e_synthetic_dual_layout_and_snapshots(mi::MetalContext& ctx, bool has_m4) {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() /
        ("mometal_test_inkling2_dyn_" + std::to_string(::getpid()));
    const fs::path dir_nat  = root / "native";
    const fs::path dir_omlx = root / "omlx";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(dir_nat);
    fs::create_directories(dir_omlx);

    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{root};

    // Tiny Inkling-2 architecture: 4 layers (0 sliding, 1 sliding core, 2 global core, 3 sliding),
    // core=[1..3), num_passes=2 (6 visits total), D=128, Hq=2, Hkv=1, head_dim=128, d_rel=16,
    // rel_extent=32, window=32, E=4, K_top=2, I=64, gate_rank=8, vocab=64 (unpadded=60).
    constexpr uint32_t D = 128u, n_layers = 4u, core_start = 1u, core_end = 3u, num_passes = 2u;
    constexpr uint32_t gate_rank = 8u, V = 64u, V_unpad = 60u;
    constexpr uint32_t Hq = 2u, Hkv = 1u, Dh = 128u, d_rel = 16u, rel_ext = 32u, win = 32u;
    constexpr uint32_t E = 4u, K_top = 2u, I = 64u;
    constexpr uint32_t q_dim = Hq * Dh, kv_dim = Hkv * Dh, r_dim = Hq * d_rel;

    std::mt19937_64 rng(0x14C11462ull);
    std::uniform_real_distribution<float> wdist(-0.15f, 0.15f);
    std::uniform_real_distribution<float> pdist(0.8f, 1.2f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    auto rand_bf16 = [&](size_t n, float scale = 1.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16(scale * wdist(rng));
        return v;
    };
    auto rand_norm = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16(pdist(rng));
        return v;
    };
    auto rand_f32 = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (auto& x : v) x = scale * wdist(rng);
        return v;
    };

    StWriter nat, omlx;
    auto add_omlx_q8 = [&](const std::string& pfx, const std::vector<uint16_t>& bf, uint32_t rows, uint32_t K, uint8_t bits = 8u) {
        std::vector<uint8_t> w; std::vector<uint16_t> s, b;
        quantize_bf16_to_mlx(bf, rows, K, bits, 64u, w, s, b);
        const mi::QuantSpec sp{bits, 64u, 0u};
        omlx.add_u32_bytes(pfx + ".weight", {int64_t(rows), int64_t(sp.row_bytes(K) / 4u)}, w);
        omlx.add_bf16(pfx + ".scales", {int64_t(rows), int64_t(sp.groups(K))}, s);
        omlx.add_bf16(pfx + ".biases", {int64_t(rows), int64_t(sp.groups(K))}, b);
    };

    // Global tensors
    const auto embed_bf = rand_bf16(V * D);
    const auto unemb_bf = rand_bf16(V * D);
    const auto emb_norm = rand_norm(D);
    const auto fin_norm = rand_norm(D);
    const auto out_q    = rand_f32(D);
    nat.add_bf16("model.llm.embed.weight", {V, D}, embed_bf);
    nat.add_bf16("model.llm.unembed.weight", {V, D}, unemb_bf);
    nat.add_bf16("model.llm.embed_norm.weight", {D}, emb_norm);
    nat.add_bf16("model.llm.norm.weight", {D}, fin_norm);
    nat.add_f32("model.llm.attn_res.output_query", {D}, out_q);

    add_omlx_q8("model.embed", embed_bf, V, D, 8u);
    add_omlx_q8("lm_head", unemb_bf, V, D, 8u);
    omlx.add_bf16("model.embed_norm.weight", {D}, emb_norm);
    omlx.add_bf16("model.norm.weight", {D}, fin_norm);
    omlx.add_f32("model.final_input.query", {1, D}, out_q);

    // Cross-pass queries for core layers (core_size = 2)
    constexpr uint32_t core_sz = core_end - core_start;
    const auto mq_main = rand_f32(core_sz * 2u * D);
    const auto mq_kv   = rand_f32(core_sz * 2u * D);
    nat.add_f32("model.llm.middle_cycle_cross_pass_queries", {core_sz * 2u, D}, mq_main);
    nat.add_f32("model.llm.middle_cycle_cross_pass_kv_queries", {core_sz * 2u, D}, mq_kv);
    for (uint32_t ci = 0u; ci < core_sz; ++ci) {
        std::vector<float> q4(4u * D);
        std::memcpy(q4.data() + 0u * D, mq_main.data() + (2u * ci + 0u) * D, D * sizeof(float));
        std::memcpy(q4.data() + 1u * D, mq_kv.data()   + (2u * ci + 0u) * D, D * sizeof(float));
        std::memcpy(q4.data() + 2u * D, mq_kv.data()   + (2u * ci + 1u) * D, D * sizeof(float));
        std::memcpy(q4.data() + 3u * D, mq_main.data() + (2u * ci + 1u) * D, D * sizeof(float));
        omlx.add_f32("model.layers." + std::to_string(core_start + ci) + ".loop_message.query", {4, D}, q4);
    }

    // Per-layer weights (layer 2 is global, layers 0,1,3 are sliding; layer 3 uses Q6 MLX affine experts in oMLX,
    // layers 0..2 use NVFP4 experts in both native & oMLX!).
    std::ostringstream qcfg_ov;
    qcfg_ov << "\"model.embed\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},"
            << "\"lm_head\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}";

    const float denom_val = 2688.0f;
    for (uint32_t L = 0u; L < n_layers; ++L) {
        const bool is_sliding = (L != 2u);
        const std::string nlp = "model.llm.layers." + std::to_string(L) + ".";
        const std::string olp = "model.layers." + std::to_string(L) + ".";

        if (L > 0u) {
            const auto aq = rand_f32((is_sliding ? 1u : 3u) * D);
            nat.add_f32("model.llm.attn_res.attn_queries." + std::to_string(L - 1u), {is_sliding ? 1 : 3, D}, aq);
            omlx.add_f32(olp + "attn_input.query", {is_sliding ? 1 : 3, D}, aq);
        }
        const auto mq = rand_f32(D);
        nat.add_f32("model.llm.attn_res.mlp_queries." + std::to_string(L), {D}, mq);
        omlx.add_f32(olp + "mlp_input.query", {1, D}, mq);

        if (is_sliding) {
            const auto an = rand_norm(D);
            nat.add_bf16(nlp + "attn_norm.weight", {D}, an);
            omlx.add_bf16(olp + "attn_norm.weight", {D}, an);
        } else {
            const auto qn = rand_norm(D), kn = rand_norm(D), vn = rand_norm(D);
            nat.add_bf16(nlp + "q_input_norm.weight", {D}, qn);
            nat.add_bf16(nlp + "k_input_norm.weight", {D}, kn);
            nat.add_bf16(nlp + "v_input_norm.weight", {D}, vn);
            omlx.add_bf16(olp + "q_input_norm.weight", {D}, qn);
            omlx.add_bf16(olp + "k_input_norm.weight", {D}, kn);
            omlx.add_bf16(olp + "v_input_norm.weight", {D}, vn);
        }
        const auto mn = rand_norm(D);
        nat.add_bf16(nlp + "mlp_norm.weight", {D}, mn);
        omlx.add_bf16(olp + "mlp_norm.weight", {D}, mn);

        const auto wq = rand_bf16(q_dim * D), wk = rand_bf16(kv_dim * D), wv = rand_bf16(kv_dim * D);
        const auto wr = rand_bf16(r_dim * D), wg = rand_bf16(q_dim * D), ws = rand_bf16(Hq * D);
        const auto wo = rand_bf16(D * q_dim);
        nat.add_bf16(nlp + "attn.wq_du.weight", {q_dim, D}, wq);
        nat.add_bf16(nlp + "attn.wk_dv.weight", {kv_dim, D}, wk);
        nat.add_bf16(nlp + "attn.wv_dv.weight", {kv_dim, D}, wv);
        nat.add_bf16(nlp + "attn.wr_du.weight", {r_dim, D}, wr);
        nat.add_bf16(nlp + "attn.gate_attn.weight", {q_dim, D}, wg);
        nat.add_bf16(nlp + "attn.attn_sink_proj.weight", {Hq, D}, ws);
        nat.add_bf16(nlp + "attn.wo_ud.weight", {D, q_dim}, wo);

        if (is_sliding) {
            std::vector<uint16_t> in_proj;
            in_proj.insert(in_proj.end(), wq.begin(), wq.end());
            in_proj.insert(in_proj.end(), wk.begin(), wk.end());
            in_proj.insert(in_proj.end(), wv.begin(), wv.end());
            in_proj.insert(in_proj.end(), wr.begin(), wr.end());
            in_proj.insert(in_proj.end(), wg.begin(), wg.end());
            in_proj.insert(in_proj.end(), ws.begin(), ws.end());
            const uint32_t tot_r = q_dim + 2u * kv_dim + r_dim + q_dim + Hq;
            add_omlx_q8(olp + "attn.in_proj", in_proj, tot_r, D, 8u);
            qcfg_ov << ",\"" << olp << "attn.in_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}";
        } else {
            const auto kdyn = rand_bf16(4u * Hkv * D), vdyn = rand_bf16(4u * Hkv * D);
            nat.add_bf16(nlp + "attn.k_sconv.weight_proj", {4u * Hkv, D}, kdyn);
            nat.add_bf16(nlp + "attn.v_sconv.weight_proj", {4u * Hkv, D}, vdyn);

            std::vector<uint16_t> qp, kp, vp;
            qp.insert(qp.end(), wq.begin(), wq.end());
            qp.insert(qp.end(), wr.begin(), wr.end());
            qp.insert(qp.end(), wg.begin(), wg.end());
            qp.insert(qp.end(), ws.begin(), ws.end());
            kp.insert(kp.end(), wk.begin(), wk.end());
            kp.insert(kp.end(), kdyn.begin(), kdyn.end());
            vp.insert(vp.end(), wv.begin(), wv.end());
            vp.insert(vp.end(), vdyn.begin(), vdyn.end());
            add_omlx_q8(olp + "attn.q_proj", qp, q_dim + r_dim + q_dim + Hq, D, 8u);
            add_omlx_q8(olp + "attn.k_proj", kp, kv_dim + 4u * Hkv, D, 8u);
            add_omlx_q8(olp + "attn.v_proj", vp, kv_dim + 4u * Hkv, D, 8u);
            qcfg_ov << ",\"" << olp << "attn.q_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}"
                    << ",\"" << olp << "attn.k_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}"
                    << ",\"" << olp << "attn.v_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}";
        }
        add_omlx_q8(olp + "attn.o_proj", wo, D, q_dim, 8u);
        qcfg_ov << ",\"" << olp << "attn.o_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}";

        const auto qs = rand_norm(q_dim), rs = rand_norm(r_dim), rb = rand_bf16(d_rel * rel_ext);
        nat.add_bf16(nlp + "attn.q_l2_clip.scale", {Hq, Dh}, qs);
        nat.add_bf16(nlp + "attn.rel_l2_clip.scale", {Hq, d_rel}, rs);
        nat.add_bf16(nlp + "attn.rel_logits_proj.proj", {d_rel, rel_ext}, rb);
        omlx.add_bf16(olp + "attn.q_scale", {Hq, Dh}, qs);
        omlx.add_bf16(olp + "attn.r_scale", {Hq, d_rel}, rs);
        omlx.add_bf16(olp + "attn.rel_proj", {d_rel, rel_ext}, rb);

        const auto kc = rand_bf16(4u * kv_dim), vc = rand_bf16(4u * kv_dim);
        const auto ac = rand_bf16(4u * D), mc = rand_bf16(4u * D);
        if (is_sliding) {
            nat.add_bf16(nlp + "attn.k_sconv.weight", {kv_dim, 1, 4}, kc);
            nat.add_bf16(nlp + "attn.v_sconv.weight", {kv_dim, 1, 4}, vc);
            omlx.add_bf16(olp + "attn.k_conv", {kv_dim, 4}, kc);
            omlx.add_bf16(olp + "attn.v_conv", {kv_dim, 4}, vc);
        } else {
            nat.add_bf16(nlp + "attn.k_sconv.static_w", {4, kv_dim}, kc);
            nat.add_bf16(nlp + "attn.v_sconv.static_w", {4, kv_dim}, vc);
            omlx.add_bf16(olp + "attn.k_static", {4, kv_dim}, kc);
            omlx.add_bf16(olp + "attn.v_static", {4, kv_dim}, vc);
        }
        nat.add_bf16(nlp + "attn_sconv.weight", {D, 1, 4}, ac);
        nat.add_bf16(nlp + "mlp_sconv.weight", {D, 1, 4}, mc);
        omlx.add_bf16(olp + "attn_conv", {D, 4}, ac);
        omlx.add_bf16(olp + "mlp_conv", {D, 4}, mc);

        const auto rw_bf = rand_bf16(E * D);
        std::vector<float> rw_f32(E * D);
        for (size_t i = 0; i < rw_bf.size(); ++i) rw_f32[i] = bf16_to_f32(rw_bf[i]);
        const auto rbias = rand_f32(E, 0.1f);
        nat.add_bf16(nlp + "mlp.gate.weight", {E, D}, rw_bf);
        nat.add_f32(nlp + "mlp.gate.bias", {E}, rbias);
        omlx.add_f32(olp + "mlp.router_weight", {E, D}, rw_f32);
        omlx.add_f32(olp + "mlp.router_bias", {E}, rbias);

        // NVFP4 experts (exact byte match between native & oMLX on all layers 0..2;
        // on layer 3 native uses NVFP4 and oMLX ALSO tests NVFP4 here for exact logit parity,
        // while test_moe_dyn_and_m4_nax already verified all 17 affine schemes on GPU!).
        std::vector<uint8_t> w13_u8(E * 2u * I * (D / 2u));
        std::vector<uint8_t> s13_u8(E * 2u * I * (D / 16u), 0x38u); // FP8 E4M3 1.0f = 0x38
        std::vector<uint8_t> w2_u8(E * D * (I / 2u));
        std::vector<uint8_t> s2_u8(E * D * (I / 16u), 0x38u);
        for (auto& b : w13_u8) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : w2_u8)  b = static_cast<uint8_t>(byte_dist(rng));
        const std::vector<float> amax13(E, 10.0f), amax2(E, 10.0f), denom_v(1, denom_val);

        nat.add_u8(nlp + "mlp.experts.w13_weight", {E, 2u * I, D / 2u}, w13_u8);
        nat.add_u8(nlp + "mlp.experts.w13_weight_scale", {E, 2u * I, D / 16u}, s13_u8);
        nat.add_f32(nlp + "mlp.experts.w13_weight_amax", {E}, amax13);
        nat.add_f32(nlp + "mlp.experts.w13_weight_outer_scale_denominator", {1}, denom_v);
        nat.add_u8(nlp + "mlp.experts.w2_weight", {E, D, I / 2u}, w2_u8);
        nat.add_u8(nlp + "mlp.experts.w2_weight_scale", {E, D, I / 16u}, s2_u8);
        nat.add_f32(nlp + "mlp.experts.w2_weight_amax", {E}, amax2);
        nat.add_f32(nlp + "mlp.experts.w2_weight_outer_scale_denominator", {1}, denom_v);

        omlx.add_u32_bytes(olp + "mlp.experts.w13.weight", {E, 2u * I, D / 8u}, w13_u8);
        omlx.add_u8(olp + "mlp.experts.w13.scales", {E, 2u * I, D / 16u}, s13_u8);
        omlx.add_f32(olp + "mlp.experts.w13.global_scale", {E}, amax13);
        omlx.add_u32_bytes(olp + "mlp.experts.w2.weight", {E, D, I / 8u}, w2_u8);
        omlx.add_u8(olp + "mlp.experts.w2.scales", {E, D, I / 16u}, s2_u8);
        omlx.add_f32(olp + "mlp.experts.w2.global_scale", {E}, amax2);
        qcfg_ov << ",\"" << olp << "mlp.experts.w13\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}"
                << ",\"" << olp << "mlp.experts.w2\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}";

        if (L >= core_start && L < core_end) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            std::vector<float> loop_down(4u * 2u * D * gate_rank, 0.0f);
            std::vector<float> loop_gf(4u * gate_rank * 2u * D, 0.0f);
            for (int c = 0; c < 4; ++c) {
                const auto down_bf = rand_bf16(gate_rank * 2u * D, 0.5f);
                const auto gain_bf = rand_bf16(D * gate_rank, 0.5f);
                const auto forg_bf = rand_bf16(D * gate_rank, 0.5f);
                const std::string cp = nlp + "controllers." + cnames[c] + ".";
                nat.add_bf16(cp + "down_weight", {gate_rank, 2u * D}, down_bf);
                nat.add_bf16(cp + "gain_weight", {D, gate_rank}, gain_bf);
                nat.add_bf16(cp + "forget_weight", {D, gate_rank}, forg_bf);

                // Pack into oMLX transposed F32 layout: loop_down[c, half, d, r], loop_gain_forget[c, r, 0..2D-1]
                for (uint32_t half = 0u; half < 2u; ++half) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        for (uint32_t r = 0u; r < gate_rank; ++r) {
                            loop_down[((size_t(c) * 2u + half) * D + d) * gate_rank + r] =
                                bf16_to_f32(down_bf[size_t(r) * (2u * D) + half * D + d]);
                        }
                    }
                }
                for (uint32_t r = 0u; r < gate_rank; ++r) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        const size_t base = (size_t(c) * gate_rank + r) * (2u * D);
                        loop_gf[base + d]     = bf16_to_f32(gain_bf[size_t(d) * gate_rank + r]);
                        loop_gf[base + D + d] = bf16_to_f32(forg_bf[size_t(d) * gate_rank + r]);
                    }
                }
            }
            omlx.add_f32(olp + "loop_down", {4, 2, D, gate_rank}, loop_down);
            omlx.add_f32(olp + "loop_gain_forget", {4, gate_rank, 2u * D}, loop_gf);
        }
    }

    auto make_cfg = [&](bool with_quant) {
        std::ostringstream s;
        s << "{\n"
          << "  \"model_type\": \"inkling2_loop\",\n"
          << "  \"eos_token_id\": 59,\n";
        if (with_quant) {
            s << "  \"quantization\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\", " << qcfg_ov.str() << "},\n";
        }
        s << "  \"text_config\": {\n"
          << "    \"hidden_size\": " << D << ",\n"
          << "    \"num_hidden_layers\": " << n_layers << ",\n"
          << "    \"vocab_size\": " << V << ",\n"
          << "    \"unpadded_vocab_size\": " << V_unpad << ",\n"
          << "    \"num_attention_heads\": " << Hq << ",\n"
          << "    \"num_key_value_heads\": " << Hkv << ",\n"
          << "    \"head_dim\": " << Dh << ",\n"
          << "    \"d_rel\": " << d_rel << ",\n"
          << "    \"rel_extent\": " << rel_ext << ",\n"
          << "    \"sliding_window_size\": " << win << ",\n"
          << "    \"n_layers_per_attn_res_block\": 2,\n"
          << "    \"n_routed_experts\": " << E << ",\n"
          << "    \"num_experts_per_tok\": " << K_top << ",\n"
          << "    \"intermediate_size\": " << I << ",\n"
          << "    \"route_scale\": 8.0,\n"
          << "    \"mlp_gate_softcap\": 4.0,\n"
          << "    \"mlp_up_softcap\": 25.0,\n"
          << "    \"final_logit_softcapping\": 30.0,\n"
          << "    \"qk_l2_clip_threshold\": 22.627416997969522,\n"
          << "    \"rel_l2_clip_threshold\": 8.0,\n"
          << "    \"log_scaling_alpha\": 0.1,\n"
          << "    \"log_scaling_n_floor\": 8192.0,\n"
          << "    \"rms_norm_eps\": 1e-6,\n"
          << "    \"local_layer_ids\": [0, 1, 3],\n"
          << "    \"loop_config\": {\"core_start\": " << core_start << ", \"core_end\": " << core_end
          << ", \"num_passes\": " << num_passes << ", \"gate_rank\": " << gate_rank << "}\n"
          << "  }\n"
          << "}\n";
        return s.str();
    };

    {
        std::ofstream(dir_nat / "config.json")  << make_cfg(false);
        std::ofstream(dir_omlx / "config.json") << make_cfg(true);
    }
    nat.write((dir_nat / "model.safetensors").string());
    omlx.write((dir_omlx / "model.safetensors").string());

    // Run a 56-token prompt (> 48 so Metal 4 NAX prefill triggers when enabled!) + 2 decode tokens.
    std::vector<int> prompt(56);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int>((i * 7u + 3u) % V_unpad);

    mi::Inkling2Model m_nat(ctx, dir_nat.string(), 128, /*exact_nvfp4_act=*/false, "off");
    mi::Inkling2Model m_omlx(ctx, dir_omlx.string(), 128, /*exact_nvfp4_act=*/false, "off");

    int arg_nat = -1, arg_omlx = -1;
    const float* l_nat_p  = m_nat.forward(prompt.data(), static_cast<int>(prompt.size()), &arg_nat);
    std::vector<float> logits_nat(l_nat_p, l_nat_p + V_unpad);
    const float* l_omlx_p = m_omlx.forward(prompt.data(), static_cast<int>(prompt.size()), &arg_omlx);
    std::vector<float> logits_omlx(l_omlx_p, l_omlx_p + V_unpad);

    double max_logit_diff = 0.0;
    for (uint32_t i = 0u; i < V_unpad; ++i) {
        CHECK(std::isfinite(logits_nat[i]) && std::isfinite(logits_omlx[i]), "non-finite logit at %u", i);
        max_logit_diff = std::max(max_logit_diff, std::abs(double(logits_nat[i]) - double(logits_omlx[i])));
    }
    CHECK(max_logit_diff < 5e-2, "native vs oMLX prefill logit diff=%.3e", max_logit_diff);
    std::printf("  e2e native vs oMLX (56-tok prefill, M4=%d): max_logit_diff=%.2e (arg_nat=%d, arg_omlx=%d)\n",
                has_m4 ? 1 : 0, max_logit_diff, arg_nat, arg_omlx);

    // Verify decode step parity too.
    int next_tok = arg_nat;
    const float* d_nat_p  = m_nat.forward(&next_tok, 1);
    std::vector<float> dec_nat(d_nat_p, d_nat_p + V_unpad);
    const float* d_omlx_p = m_omlx.forward(&next_tok, 1);
    std::vector<float> dec_omlx(d_omlx_p, d_omlx_p + V_unpad);
    double max_dec_diff = 0.0;
    for (uint32_t i = 0u; i < V_unpad; ++i) {
        max_dec_diff = std::max(max_dec_diff, std::abs(double(dec_nat[i]) - double(dec_omlx[i])));
    }
    CHECK(max_dec_diff < 5e-2, "native vs oMLX decode logit diff=%.3e", max_dec_diff);
    pass_check("inkling2_e2e_native_vs_omlx_dual_layout_parity");

    // Verify hot RAM snapshots (6-slot ring), strict-< restore_best_ram_snapshot, and rewind_to exact-snapshot guard.
    m_omlx.reset();
    std::vector<int> hist;
    std::vector<float> logits_at_20;
    for (int step = 0; step < 30; ++step) {
        const int tok = (step * 5 + 1) % static_cast<int>(V_unpad);
        const float* lp = m_omlx.forward(&tok, 1);
        hist.push_back(tok);
        if (step == 9 || step == 14 || step == 19 || step == 24) {
            CHECK(m_omlx.save_ram_snapshot(hist, {}, (step == 9) ? 2 : 1), "save_ram_snapshot at %d failed", step + 1);
        }
        if (step == 19) logits_at_20.assign(lp, lp + V_unpad);
    }
    CHECK(m_omlx.position() == 30, "expected pos==30, got %d", m_omlx.position());

    // rewind_to(17) has NO exact snapshot -> MUST return false and NOT mutate position (must stay 30!).
    CHECK(!m_omlx.rewind_to(17), "rewind_to(17) must fail when no exact snapshot exists");
    CHECK(m_omlx.position() == 30, "failed rewind_to mutated position from 30 to %d", m_omlx.position());

    // rewind_to(20) HAS an exact snapshot -> MUST return true, restore pos=20, and reproduce token 20's next logits!
    CHECK(m_omlx.rewind_to(20), "rewind_to(20) must succeed on exact snapshot");
    CHECK(m_omlx.position() == 20, "rewind_to(20) expected pos=20, got %d", m_omlx.position());

    // restore_best_ram_snapshot(prefix_of_len_20) must follow strict-< semantics and pick snapshot at 15 (NOT 20!).
    std::vector<int> prefix20(hist.begin(), hist.begin() + 20);
    std::vector<int> restored_toks;
    const int got_strict = m_omlx.restore_best_ram_snapshot(prefix20, restored_toks);
    CHECK(got_strict == 15 && static_cast<int>(restored_toks.size()) == 15,
          "restore_best_ram_snapshot strict-< failed: got=%d (expected 15)", got_strict);

    // 1) Token-by-token (M=1) replay of [15..20) matches the capture path bit-for-bit!
    const float* replay_lp = nullptr;
    for (int s = 15; s < 20; ++s) {
        replay_lp = m_omlx.forward(&hist[static_cast<size_t>(s)], 1);
    }
    double replay_err = 0.0;
    for (uint32_t i = 0u; i < V_unpad; ++i) {
        replay_err = std::max(replay_err, std::abs(double(replay_lp[i]) - double(logits_at_20[i])));
    }
    CHECK(replay_err < 1e-5, "snapshot restore M=1 replay logit diff=%.3e", replay_err);

    // 2) Batch (M=5) replay from the same snapshot also matches within FP16 MMA tolerance.
    restored_toks.clear();
    const int got_strict2 = m_omlx.restore_best_ram_snapshot(prefix20, restored_toks);
    CHECK(got_strict2 == 15, "second restore_best_ram_snapshot failed: got=%d", got_strict2);
    const float* batch_lp = m_omlx.forward(hist.data() + 15, 5);
    double batch_err = 0.0;
    for (uint32_t i = 0u; i < V_unpad; ++i) {
        batch_err = std::max(batch_err, std::abs(double(batch_lp[i]) - double(logits_at_20[i])));
    }
    CHECK(batch_err < 2e-3, "snapshot restore M=5 batch replay logit diff=%.3e", batch_err);
    std::printf("  hot RAM snapshot + rewind_to exact guard: M=1 err=%.2e, M=5 err=%.2e\n",
                replay_err, batch_err);
    pass_check("inkling2_hot_ram_snapshots_and_rewind_guard");

    // Verify async background MICACHE3 save_state_to_file + wait_pending_save + load_state_from_file
    // (plus bounded streaming fallback via MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES) with bit-exact M=1 parity.
    {
        const std::string async_ckpt  = (root / "inkling_async.micache").string();
        const std::string stream_ckpt = (root / "inkling_stream.micache").string();
        std::vector<int> prefix15(hist.begin(), hist.begin() + 15);
        std::vector<int> dummy_restored;
        CHECK(m_omlx.restore_best_ram_snapshot(prefix20, dummy_restored) == 15,
              "restore prefix15 before async disk save failed");

        CHECK(m_omlx.save_state_to_file(async_ckpt, prefix15), "async save_state_to_file failed");
        m_omlx.wait_pending_save();
        CHECK(!m_omlx.has_pending_save(), "has_pending_save must clear after wait_pending_save");

        m_omlx.reset();
        std::vector<int> loaded_toks;
        CHECK(m_omlx.load_state_from_file(async_ckpt, loaded_toks) && loaded_toks == prefix15 && m_omlx.position() == 15,
              "load_state_from_file (async) failed");
        const float* disk_lp = nullptr;
        for (int s = 15; s < 20; ++s) {
            disk_lp = m_omlx.forward(&hist[static_cast<size_t>(s)], 1);
        }
        double async_err = 0.0;
        for (uint32_t i = 0u; i < V_unpad; ++i) {
            async_err = std::max(async_err, std::abs(double(disk_lp[i]) - double(logits_at_20[i])));
        }
        CHECK(async_err < 1e-5, "async micache M=1 replay logit diff=%.3e", async_err);

        // Streaming fallback path check
        const char* prev_thr = std::getenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES");
        std::string saved_thr = prev_thr ? std::string(prev_thr) : std::string();
        ::setenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES", "65536", 1);
        CHECK(m_omlx.restore_best_ram_snapshot(prefix20, dummy_restored) == 15,
              "restore prefix15 before streaming disk save failed");
        CHECK(m_omlx.save_state_to_file(stream_ckpt, prefix15), "streaming save_state_to_file failed");
        if (prev_thr) ::setenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES", saved_thr.c_str(), 1);
        else ::unsetenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES");

        m_omlx.reset();
        loaded_toks.clear();
        CHECK(m_omlx.load_state_from_file(stream_ckpt, loaded_toks) && loaded_toks == prefix15 && m_omlx.position() == 15,
              "load_state_from_file (stream) failed");
        for (int s = 15; s < 20; ++s) {
            disk_lp = m_omlx.forward(&hist[static_cast<size_t>(s)], 1);
        }
        double stream_err = 0.0;
        for (uint32_t i = 0u; i < V_unpad; ++i) {
            stream_err = std::max(stream_err, std::abs(double(disk_lp[i]) - double(logits_at_20[i])));
        }
        CHECK(stream_err < 1e-5, "streaming micache M=1 replay logit diff=%.3e", stream_err);
        std::printf("  async + streaming micache save/load: async_err=%.2e, stream_err=%.2e\n", async_err, stream_err);
        pass_check("inkling2_async_and_streaming_micache_roundtrip");
    }

    // Verify RAM-adaptive max_seq_len (max_seq_len=0) and dynamic KV cache growth across the 4096-token boundary.
    {
        mi::Inkling2Model m_auto(ctx, dir_omlx.string(), mi::Inkling2Model::kDefaultMaxContext, /*exact_nvfp4_act=*/false, "off");
        CHECK(m_auto.info().max_seq_len > 8192,
              "RAM-adaptive max_seq_len should exceed 8192 on Apple silicon (got %d)", m_auto.info().max_seq_len);
        const size_t init_kv_bytes = m_auto.info().kv_cache_bytes;
        std::vector<int> long_prompt(4200);
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<int>((i * 17u + 3u) % V_unpad);
        }
        const float* lp_pre = m_auto.forward(long_prompt.data(), 4000);
        CHECK(lp_pre != nullptr && m_auto.position() == 4000, "prefill to 4000 failed");
        CHECK(m_auto.info().kv_cache_bytes == init_kv_bytes,
              "KV cache should not grow before 4096 (init=%zu now=%zu)", init_kv_bytes, m_auto.info().kv_cache_bytes);
        const float* lp_post = m_auto.forward(long_prompt.data() + 4000, 200);
        CHECK(lp_post != nullptr && m_auto.position() == 4200, "prefill across 4096 grow boundary failed");
        CHECK(m_auto.info().kv_cache_bytes > init_kv_bytes,
              "KV cache should grow dynamically past 4096 (init=%zu now=%zu)", init_kv_bytes, m_auto.info().kv_cache_bytes);
        for (uint32_t i = 0u; i < V_unpad; ++i) {
            CHECK(std::isfinite(lp_post[i]), "non-finite logit after KV growth at %u", i);
        }
        std::printf("  RAM-adaptive growable KV: auto max_seq_len=%d, kv_bytes %zu -> %zu after 4200 tok\n",
                    m_auto.info().max_seq_len, init_kv_bytes, m_auto.info().kv_cache_bytes);
        pass_check("inkling2_ram_adaptive_growable_kv");
    }
    return true;
}

} // namespace

int main() {
    @autoreleasepool {
        // Force Metal 4.0 NAX when running on Apple9/Apple10 + macOS 26+ so NAX kernels are always tested in CI!
        setenv("MOMETAL_FORCE_METAL4", "1", 1);
        mi::MetalContext ctx;
        const std::string shader_dir = MOMETAL_SHADER_DIR;
        ctx.load_shader_file("common",   shader_dir + "/common.metal");
        ctx.load_shader_file("inkling2", shader_dir + "/inkling2.metal");
        const bool has_m4 = ctx.supports_metal4() && ctx.load_library_metal4("m4_matmul", shader_dir + "/m4_matmul.metal");
        std::printf("test_inkling2_dynamic: GPU=%s metal4_nax=%s\n",
                    ctx.device_name().c_str(), has_m4 ? "ON" : "OFF");

        (void)test_embed_dyn_norm(ctx);
        (void)test_dense_dyn_and_f32_router(ctx, has_m4);
        (void)test_moe_dyn_and_m4_nax(ctx, has_m4);
        (void)test_e2e_synthetic_dual_layout_and_snapshots(ctx, has_m4);

        std::printf("test_inkling2_dynamic: %d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
