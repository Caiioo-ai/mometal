// Qwen4 hyper-connection small path (src/models/qwen4/qwen4_hc.mm: the DOWNV / UPV kernels, M <= MOMETAL_HC_SMALL_MAX
// rows) on every row-block width, against a CPU float64 reference of layers.py GatedResidual.
//
// The 2..4-row DOWNV kernels dispatch HC * down_sps simdgroups (512 threads). AGX lowers a pipeline's
// maxTotalThreadsPerThreadgroup with the kernel's register use, so some GPUs cannot run them (Apple M1 Max: 448 threads
// for 2 rows on unaligned weights, 384 for 3 and 4 rows); HyperConn then takes the rows in narrower blocks.
// MOMETAL_HC_SMALL_BLOCK = 1..4 caps the block on any GPU, so every width this GPU runs is compared here with the
// reference and with the 1-row blocks, on 16-byte aligned and unaligned weights, in serial and concurrent encoders.
// (The 2- and 3-row UPV kernels hold the low-rank activations as fp16, the 1- and 4-row ones as fp32: block widths
// agree to fp16 rounding in x, and to fp32 rounding in inject, which only the DOWNV kernels produce.)
//
// Synthetic Q4_G64 weights at the model's dimensions (D 2048, HC 4, R 256): needs no model and no reference dumps.
//
// Build (from the repository root):
//   cmake --build build --target test_qwen4_hc_small
// Run:
//   ./test_qwen4_hc_small
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t D = 2048, HC = 4, R = 256, KH = HC * D, N_DOWN = R + HC;
constexpr float EPS = 1e-6f;

int g_pass = 0, g_fail = 0;
id<MTLDevice> g_dev;
id<MTLCommandQueue> g_q;

void check(bool ok, const std::string& what) {
    if (!ok) std::printf("  FAIL  %s\n", what.c_str());
    (ok ? g_pass : g_fail)++;
}

float bf16_value(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float f) {   // truncation; the reference reads the stored value back
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

// One MLX 4-bit affine matrix (group size 64): the packed tensors and its dequantized float64 values.
struct SynQ4 {
    uint32_t out = 0, in = 0;
    std::vector<uint32_t> w;       // [out, in / 8], nibbles LSB first
    std::vector<uint16_t> s, b;    // bf16 [out, in / 64]
    std::vector<double> dense;     // [out, in]
};

SynQ4 make_q4(std::mt19937& rng, uint32_t out, uint32_t in, float scale) {
    SynQ4 q;
    q.out = out;
    q.in = in;
    q.w.resize(size_t(out) * (in / 8u));
    q.s.resize(size_t(out) * (in / 64u));
    q.b.resize(q.s.size());
    q.dense.resize(size_t(out) * in);
    std::uniform_real_distribution<float> us(0.5f, 1.5f), ub(-8.5f, -6.5f);
    for (uint32_t& v : q.w) v = rng();
    for (size_t g = 0; g < q.s.size(); ++g) {
        const float sc = scale * us(rng);
        q.s[g] = bf16_of(sc);
        q.b[g] = bf16_of(ub(rng) * sc);
    }
    for (uint32_t r = 0; r < out; ++r)
        for (uint32_t k = 0; k < in; ++k) {
            const uint32_t nib = (q.w[size_t(r) * (in / 8u) + k / 8u] >> (4u * (k % 8u))) & 15u;
            const size_t g = size_t(r) * (in / 64u) + k / 64u;
            q.dense[size_t(r) * in + k] = double(nib) * double(bf16_value(q.s[g])) + double(bf16_value(q.b[g]));
        }
    return q;
}

struct Syn {
    std::vector<uint16_t> norm;   // bf16 [HC * D]
    SynQ4 down, up;               // [R + HC, HC * D], [HC * D, R]
};

Syn make_syn(uint32_t seed) {
    std::mt19937 rng(seed);
    Syn w;
    std::uniform_real_distribution<float> un(0.6f, 1.4f);
    w.norm.resize(KH);
    for (uint16_t& v : w.norm) v = bf16_of(un(rng));
    w.down = make_q4(rng, N_DOWN, KH, 0.004f);
    w.up = make_q4(rng, KH, R, 0.1f);
    return w;
}

mi::TensorView view(const void* data, size_t nbytes, mi::DType dtype, std::vector<int64_t> shape, size_t off) {
    id<MTLBuffer> b = [g_dev newBufferWithLength:nbytes + off options:MTLResourceStorageModeShared];
    std::memcpy(static_cast<uint8_t*>([b contents]) + off, data, nbytes);
    mi::TensorView t;
    t.buffer = b;
    t.offset = off;
    t.nbytes = nbytes;
    t.host_ptr = static_cast<const uint8_t*>([b contents]) + off;
    t.dtype = dtype;
    t.shape = std::move(shape);
    return t;
}

q4m::Q4W q4w(const SynQ4& q, uint32_t rows, size_t off) {
    q4m::Q4W o;
    o.out = rows;
    o.in = q.in;
    o.w = view(q.w.data(), size_t(rows) * (q.in / 8u) * 4u, mi::DType::U32, {rows, q.in / 8u}, off);
    o.s = view(q.s.data(), size_t(rows) * (q.in / 64u) * 2u, mi::DType::BF16, {rows, q.in / 64u}, off);
    o.b = view(q.b.data(), size_t(rows) * (q.in / 64u) * 2u, mi::DType::BF16, {rows, q.in / 64u}, off);
    return o;
}

// The weights in buffers at byte offset `off` (0: 16-byte aligned). The final mixer's down matrix has no inject rows.
q4m::HcWeights hc_weights(const Syn& w, bool combine, size_t off) {
    q4m::HcWeights o;
    o.norm = view(w.norm.data(), size_t(KH) * 2u, mi::DType::BF16, {KH}, off);
    o.down = q4w(w.down, combine ? N_DOWN : R, off);
    o.up = q4w(w.up, KH, off);
    return o;
}

// Exercise nonzero scheme codes. Use the same 0..15 codes for Q8 so the Q4
// reference still applies. For BF16, round the reference to the stored weights.
q4m::Q4W dynamic_weight(SynQ4& q, uint32_t rows, size_t off, bool bf16) {
    const size_t count = size_t(rows) * q.in;
    if (bf16) {
        std::vector<uint16_t> w(count);
        for (size_t i = 0; i < count; ++i) {
            w[i] = bf16_of(static_cast<float>(q.dense[i]));
            q.dense[i] = bf16_value(w[i]);
        }
        q4m::Q4W o;
        o.out = rows;
        o.in = q.in;
        o.qspec = mi::QuantSpec::bf16();
        o.w = view(w.data(), count * 2u, mi::DType::BF16, {rows, q.in}, off);
        o.s = o.b = o.w;  // unused, as in load_q4w
        return o;
    }
    auto o = q4w(q, rows, off);
    std::vector<uint8_t> w(count);
    for (size_t i = 0; i < count; ++i) w[i] = (q.w[i / 8] >> (4 * (i % 8))) & 15u;
    o.qspec = mi::QuantSpec{8, 64, 0};
    o.w = view(w.data(), count, mi::DType::U32, {rows, q.in / 4u}, off);
    return o;
}

struct MixOut { std::vector<double> x, inj; };

// n = per-stream RMSNorm(h) * norm; t = down(n); x = mean over s of sigmoid(up(silu(t[:R] / HC)))[s] * n[s];
// inject = 2 * sigmoid(t[R:] / HC).
MixOut ref_mix(const Syn& w, const std::vector<float>& h, uint32_t M, bool combine) {
    MixOut o;
    o.x.resize(size_t(M) * D);
    if (combine) o.inj.resize(size_t(M) * HC);
    const uint32_t N = combine ? N_DOWN : R;
    std::vector<double> n(KH), a(R), t(N);
    for (uint32_t m = 0; m < M; ++m) {
        const float* hm = h.data() + size_t(m) * KH;
        for (uint32_t s = 0; s < HC; ++s) {
            double ss = 0;
            for (uint32_t d = 0; d < D; ++d) ss += double(hm[s * D + d]) * double(hm[s * D + d]);
            const double rinv = 1.0 / std::sqrt(ss / D + double(EPS));
            for (uint32_t d = 0; d < D; ++d) n[s * D + d] = double(hm[s * D + d]) * rinv * double(bf16_value(w.norm[s * D + d]));
        }
        for (uint32_t r = 0; r < N; ++r) {
            const double* row = w.down.dense.data() + size_t(r) * KH;
            double acc = 0;
            for (uint32_t k = 0; k < KH; ++k) acc += row[k] * n[k];
            t[r] = acc / HC;
        }
        for (uint32_t r = 0; r < R; ++r) a[r] = t[r] / (1.0 + std::exp(-t[r]));
        for (uint32_t s = 0; combine && s < HC; ++s) o.inj[size_t(m) * HC + s] = 2.0 / (1.0 + std::exp(-t[R + s]));
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0;
            for (uint32_t s = 0; s < HC; ++s) {
                const double* row = w.up.dense.data() + size_t(s * D + d) * R;
                double u = 0;
                for (uint32_t r = 0; r < R; ++r) u += row[r] * a[r];
                acc += n[s * D + d] / (1.0 + std::exp(-u));
            }
            o.x[size_t(m) * D + d] = acc / HC;
        }
    }
    return o;
}

struct Err { double max_abs = 0, rel_l2 = 0; };
Err err(const std::vector<double>& a, const std::vector<double>& ref) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {mx, std::sqrt(num / std::max(den, 1e-300))};
}

id<MTLBuffer> buf_f32(const float* p, size_t n) {
    return [g_dev newBufferWithBytes:p length:n * 4 options:MTLResourceStorageModeShared];
}
id<MTLBuffer> buf_zero(size_t bytes) {
    id<MTLBuffer> b = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    std::memset([b contents], 0, bytes);
    return b;
}
std::vector<double> f64_of_half(id<MTLBuffer> b, size_t n) {
    const __fp16* p = static_cast<const __fp16*>([b contents]);
    return std::vector<double>(p, p + n);
}
std::vector<double> f64_of_f32(id<MTLBuffer> b, size_t n) {
    const float* p = static_cast<const float*>([b contents]);
    return std::vector<double>(p, p + n);
}

template <class Fn>
void run(bool concurrent, Fn&& fn) {
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLComputeCommandEncoder> enc =
        concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
    fn(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("command buffer failed");
}

MixOut gpu_mix(q4m::HyperConn& hc, const q4m::HcWeights& w, const std::vector<float>& h, uint32_t M, bool combine, bool concurrent) {
    id<MTLBuffer> hb = buf_f32(h.data(), size_t(M) * KH);
    id<MTLBuffer> xb = buf_zero(size_t(M) * D * 2), ib = buf_zero(size_t(M) * HC * 4);
    run(concurrent, [&](id<MTLComputeCommandEncoder> enc) {
        if (combine) hc.encode_mix(enc, w, hb, xb, ib, M);
        else hc.encode_final(enc, w, hb, xb, M);
    });
    MixOut o;
    o.x = f64_of_half(xb, size_t(M) * D);
    if (combine) o.inj = f64_of_f32(ib, size_t(M) * HC);
    return o;
}

// A HyperConn whose small path takes every M, in blocks of at most `block` rows (0: the widest the GPU runs).
std::unique_ptr<q4m::HyperConn> make_hc(uint32_t block) {
    setenv("MOMETAL_HC_SMALL_MAX", "512", 1);
    if (block != 0u) setenv("MOMETAL_HC_SMALL_BLOCK", std::to_string(block).c_str(), 1);
    else unsetenv("MOMETAL_HC_SMALL_BLOCK");
    auto hc = std::make_unique<q4m::HyperConn>();
    hc->init(g_dev, q4m::Dims{});
    unsetenv("MOMETAL_HC_SMALL_MAX");
    unsetenv("MOMETAL_HC_SMALL_BLOCK");
    return hc;
}

}  // namespace

int main() {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (g_dev == nil) {
            std::printf("test_qwen4_hc_small: skipped (no Metal device)\n");
            return 0;
        }
        g_q = [g_dev newCommandQueue];
        std::printf("device: %s\n", [[g_dev name] UTF8String]);
        try {
            // The default configuration must initialize on every GPU (it did not on Apple M1 Max).
            unsetenv("MOMETAL_HC_SMALL_MAX");
            unsetenv("MOMETAL_HC_SMALL_BLOCK");
            q4m::HyperConn hc_default;
            hc_default.init(g_dev, q4m::Dims{});
            std::unique_ptr<q4m::HyperConn> hc_block[5];
            for (uint32_t b = 0; b <= 4u; ++b) hc_block[b] = make_hc(b);
            check(true, "init");

            const Syn w = make_syn(20261212u);
            constexpr uint32_t M_MAX = 9;
            std::vector<float> h(size_t(M_MAX) * KH);
            {
                std::mt19937 rng(7u);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (uint32_t m = 0; m < M_MAX; ++m)
                    for (uint32_t s = 0; s < HC; ++s) {
                        const float amp = 0.05f * float(1u << (2u * ((m + s) % 5u)));   // streams of very different RMS
                        for (uint32_t d = 0; d < D; ++d) h[size_t(m) * KH + s * D + d] = amp * nd(rng);
                    }
            }

            // Output x is fp16 (rel_l2 3.2e-4 from its rounding alone, measured on the 1-row kernels) and inject is an
            // fp32 sum over HC * D products (1.1e-7 measured).
            constexpr double TOL_X = 1.2e-3, TOL_INJ = 2e-5, TOL_BLOCK_INJ = 2e-6;
            Err worst_x, worst_inj, worst_bx, worst_bi;
            for (const bool combine : {true, false}) {
                for (const size_t off : {size_t(0), size_t(8), size_t(15)}) {
                    const q4m::HcWeights gw = hc_weights(w, combine, off);
                    for (const uint32_t M : {1u, 2u, 3u, 4u, 5u, 7u, 9u}) {
                        const MixOut ref = ref_mix(w, h, M, combine);
                        const MixOut one = gpu_mix(*hc_block[1], gw, h, M, combine, false);
                        const std::string tag = std::string(combine ? "mix" : "final") + " off=" + std::to_string(off) +
                                                " M=" + std::to_string(M);
                        for (uint32_t b = 0; b <= 4u; ++b) {
                            const std::string bt = tag + " block=" + (b == 0u ? std::string("auto") : std::to_string(b));
                            const MixOut got = (b == 1u) ? one : gpu_mix(*hc_block[b], gw, h, M, combine, false);
                            const Err ex = err(got.x, ref.x), ei = err(got.inj, ref.inj);
                            worst_x.rel_l2 = std::max(worst_x.rel_l2, ex.rel_l2);
                            worst_x.max_abs = std::max(worst_x.max_abs, ex.max_abs);
                            worst_inj.rel_l2 = std::max(worst_inj.rel_l2, ei.rel_l2);
                            worst_inj.max_abs = std::max(worst_inj.max_abs, ei.max_abs);
                            check(std::isfinite(ex.rel_l2) && ex.rel_l2 <= TOL_X, bt + ": x vs float64 reference, rel_l2 " + std::to_string(ex.rel_l2));
                            check(!combine || (std::isfinite(ei.rel_l2) && ei.rel_l2 <= TOL_INJ),
                                  bt + ": inject vs float64 reference, rel_l2 " + std::to_string(ei.rel_l2));
                            // Any block width against 1-row blocks.
                            const Err bx = err(got.x, one.x), bi = err(got.inj, one.inj);
                            worst_bx.rel_l2 = std::max(worst_bx.rel_l2, bx.rel_l2);
                            worst_bx.max_abs = std::max(worst_bx.max_abs, bx.max_abs);
                            worst_bi.rel_l2 = std::max(worst_bi.rel_l2, bi.rel_l2);
                            worst_bi.max_abs = std::max(worst_bi.max_abs, bi.max_abs);
                            check(bx.rel_l2 <= TOL_X && bi.rel_l2 <= TOL_BLOCK_INJ,
                                  bt + ": vs 1-row blocks, rel_l2 x " + std::to_string(bx.rel_l2) + " inject " + std::to_string(bi.rel_l2));
                            // encode_mix places its own barriers: a concurrent encoder must give the same bits.
                            const MixOut conc = gpu_mix(*hc_block[b], gw, h, M, combine, true);
                            check(conc.x == got.x && conc.inj == got.inj, bt + ": concurrent encoder == serial");
                        }
                        // The default routing (small path up to 2 rows, then the 8-row and GEMM kernels).
                        const MixOut def = gpu_mix(hc_default, gw, h, M, combine, false);
                        const Err ex = err(def.x, ref.x), ei = err(def.inj, ref.inj);
                        check(std::isfinite(ex.rel_l2) && ex.rel_l2 <= 4e-3, tag + " default: x vs float64 reference, rel_l2 " + std::to_string(ex.rel_l2));
                        check(!combine || (std::isfinite(ei.rel_l2) && ei.rel_l2 <= 4e-3),
                              tag + " default: inject vs float64 reference, rel_l2 " + std::to_string(ei.rel_l2));
                        if (M <= 2u) {   // the default small path is the same kernels as hc_block[0]
                            const MixOut autob = gpu_mix(*hc_block[0], gw, h, M, combine, false);
                            check(def.x == autob.x && def.inj == autob.inj, tag + " default == small path, widest block");
                        }
                    }
                }
            }
            std::printf("small path vs float64 reference: x max_abs %.3e rel_l2 %.3e (tol %.1e) | inject max_abs %.3e rel_l2 %.3e (tol %.1e)\n",
                        worst_x.max_abs, worst_x.rel_l2, TOL_X, worst_inj.max_abs, worst_inj.rel_l2, TOL_INJ);
            std::printf("block widths vs 1-row blocks:    x max_abs %.3e rel_l2 %.3e (tol %.1e) | inject max_abs %.3e rel_l2 %.3e (tol %.1e)\n",
                        worst_bx.max_abs, worst_bx.rel_l2, TOL_X, worst_bi.max_abs, worst_bi.rel_l2, TOL_BLOCK_INJ);

            // Independent DOWN/UP alignment and scheme, including cached dynamic pipelines.
            for (bool down_bf16 : {false, true}) {
                for (bool up_bf16 : {false, true}) {
                    Syn dyn = w;
                    for (bool combine : {true, false}) {
                        for (size_t off : {size_t(0), size_t(8)}) {
                            q4m::HcWeights gw;
                            gw.norm = view(dyn.norm.data(), size_t(KH) * 2u, mi::DType::BF16, {KH}, 0);
                            gw.down = dynamic_weight(dyn.down, combine ? N_DOWN : R, off, down_bf16);
                            gw.up = dynamic_weight(dyn.up, KH, 8 - off, up_bf16);
                            for (uint32_t M : {1u, 2u, 3u, 4u, 5u}) {
                                const auto ref = ref_mix(dyn, h, M, combine);
                                const auto got = gpu_mix(*hc_block[0], gw, h, M, combine, true);
                                const auto ex = err(got.x, ref.x), ei = err(got.inj, ref.inj);
                                const std::string tag = std::string(combine ? "mix " : "final ") +
                                    (down_bf16 ? "BF16/" : "Q8/") + (up_bf16 ? "BF16" : "Q8") +
                                    " down offset=" + std::to_string(off) + " M=" + std::to_string(M);
                                check(ex.rel_l2 <= TOL_X && ei.rel_l2 <= TOL_INJ, tag + " vs CPU reference");
                            }
                        }
                    }
                }
            }

            // encode_inject_mix (h += inject * y, then the mixer) on the small path, unaligned weights.
            {
                constexpr uint32_t M = 2;
                const q4m::HcWeights gw = hc_weights(w, true, 8);
                std::mt19937 rng(11u);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> y(size_t(M) * D), inj0(size_t(M) * HC), h2(h.begin(), h.begin() + size_t(M) * KH);
                for (float& v : y) v = nd(rng);
                for (float& v : inj0) v = 1.0f + 0.5f * nd(rng);
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t s = 0; s < HC; ++s)
                        for (uint32_t d = 0; d < D; ++d) h2[size_t(m) * KH + s * D + d] += inj0[m * HC + s] * y[size_t(m) * D + d];
                const MixOut ref = ref_mix(w, h2, M, true);
                for (q4m::HyperConn* hc : {&hc_default, hc_block[1].get()}) {
                    id<MTLBuffer> hb = buf_f32(h.data(), size_t(M) * KH), yb = buf_f32(y.data(), y.size());
                    id<MTLBuffer> ib = buf_f32(inj0.data(), inj0.size()), xb = buf_zero(size_t(M) * D * 2);
                    run(true, [&](id<MTLComputeCommandEncoder> enc) { hc->encode_inject_mix(enc, gw, hb, yb, xb, ib, M); });
                    const Err ex = err(f64_of_half(xb, size_t(M) * D), ref.x), ei = err(f64_of_f32(ib, size_t(M) * HC), ref.inj);
                    check(ex.rel_l2 <= TOL_X && ei.rel_l2 <= TOL_INJ, "inject_mix M=2 vs float64 reference, rel_l2 " + std::to_string(ex.rel_l2));
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
        std::printf("%d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
