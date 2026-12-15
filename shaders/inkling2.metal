#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
#include "core/mometal_quant.h"
using namespace metal;

constant bool FC_INK_NORM1   [[function_constant(0)]];
constant bool FC_INK_DYN     [[function_constant(1)]];
constant bool FC_INK_MXFP8   [[function_constant(2)]];
constant uint FC_INK_QS_RAW  [[function_constant(3)]];
constant bool FC_INK_A16_RAW [[function_constant(4)]];
constant bool FC_INK_W_F32_R [[function_constant(5)]];
constant bool FC_INK_STATIC  = !FC_INK_DYN;
constant bool FC_INK_NVFP4   = !FC_INK_MXFP8;
constant uint FC_INK_QS      = is_function_constant_defined(FC_INK_QS_RAW) ? FC_INK_QS_RAW : 0u;
constant bool FC_INK_A16     = is_function_constant_defined(FC_INK_A16_RAW) && FC_INK_A16_RAW;
constant bool FC_INK_W_F32   = is_function_constant_defined(FC_INK_W_F32_R) && FC_INK_W_F32_R;

// Loaders for safetensors data at any byte offset. packed_uchar2 / packed_uchar4 have 1-byte
// alignment in MSL, so these loads are defined for unaligned pointers and the host needs no
// aligned copy of the weights.
inline ushort ink_load_u16(const device uchar* base, ulong elem_idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline float ink_load_bf16(const device uchar* base, ulong elem_idx) {
    return bf16_to_f32(ink_load_u16(base, elem_idx));
}

inline uint ink_load_u32(const device uchar* base, ulong word_idx) {
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (word_idx << 2))));
}

inline float ink_load_w(const device uchar* base, ulong elem_idx) {
    if (FC_INK_W_F32) return as_type<float>(ink_load_u32(base, elem_idx));
    return ink_load_bf16(base, elem_idx);
}

// FP32-accurate dequantization of 16 contiguous elements at `k_elem` (multiple of 16) into threadgroup half4[4].
// Computes fma(float4(q), sc, bi) in FP32 before clamping to FP16 so small Q8 scales never lose subnormal precision.
inline void ink_dequant16_to_tg(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned, threadgroup half4* dst
) {
    half4 q0, q1, q2, q3;
    tfc_unpack16_codes_h4(row_w, k_elem, code, aligned, q0, q1, q2, q3);
    if (qscheme_is_unquant(code)) {
        dst[0] = q0; dst[1] = q1; dst[2] = q2; dst[3] = q3;
    } else {
        const uint gi = qscheme_group_idx(k_elem, code);
        const float4 sc = float4(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul)));
        const float4 bi = float4(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul)));
        dst[0] = clamp_f16x4(fma(float4(q0), sc, bi));
        dst[1] = clamp_f16x4(fma(float4(q1), sc, bi));
        dst[2] = clamp_f16x4(fma(float4(q2), sc, bi));
        dst[3] = clamp_f16x4(fma(float4(q3), sc, bi));
    }
}

__attribute__((always_inline)) inline uint ink_ld_u32_a(const device uchar* p, bool aligned4) {
    if (aligned4) return *(const device uint*)p;
    return tfc_ld_u32_b(p);
}

__attribute__((always_inline)) inline uint2 ink_ld_u32x2_a(const device uchar* p, bool aligned8) {
    if (aligned8) return *(const device uint2*)p;
    return uint2(tfc_ld_u32_b(p), tfc_ld_u32_b(p + 4u));
}

__attribute__((always_inline)) inline uint4 ink_ld_u32x4_a(const device uchar* p, bool aligned16) {
    if (aligned16) return *(const device uint4*)p;
    return uint4(tfc_ld_u32_b(p), tfc_ld_u32_b(p + 4u), tfc_ld_u32_b(p + 8u), tfc_ld_u32_b(p + 12u));
}

// Zero-copy 4-byte-aligned shifted word loaders for unaligned safetensors shards.
// align_ctrl == 0: legacy fallback (aligned16 ? uint : packed_uchar4).
// align_ctrl in [4..7]: `p` is 4-byte aligned, logical data starts at `p + (align_ctrl & 3u)`,
//                       and buffer has 4-byte aligned tail padding (guaranteed by page-aligned mmap).
__attribute__((always_inline)) inline uint2 ink_ld_w2(const device uchar* p, bool aligned16, uint align_ctrl) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) return uint2(wp[0], wp[1]);
        const uint rsh = 32u - sh;
        const uint a = wp[0], b = wp[1], c = wp[2];
        return uint2((a >> sh) | (b << rsh), (b >> sh) | (c << rsh));
    }
    return ink_ld_u32x2_a(p, aligned16);
}

__attribute__((always_inline)) inline void ink_ld_w3(const device uchar* p, bool aligned16, uint align_ctrl,
                      thread uint& w0, thread uint& w1, thread uint& w2) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) {
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2];
        } else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3];
            w0 = (a >> sh) | (b << rsh);
            w1 = (b >> sh) | (c << rsh);
            w2 = (c >> sh) | (d << rsh);
        }
        return;
    }
    w0 = ink_ld_u32_a(p + 0u, aligned16);
    w1 = ink_ld_u32_a(p + 4u, aligned16);
    w2 = ink_ld_u32_a(p + 8u, aligned16);
}

__attribute__((always_inline)) inline uint4 ink_ld_w4(const device uchar* p, bool aligned16, uint align_ctrl) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) return uint4(wp[0], wp[1], wp[2], wp[3]);
        const uint rsh = 32u - sh;
        const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4];
        return uint4((a >> sh) | (b << rsh), (b >> sh) | (c << rsh),
                     (c >> sh) | (d << rsh), (d >> sh) | (e << rsh));
    }
    return ink_ld_u32x4_a(p, aligned16);
}

__attribute__((always_inline)) inline void ink_ld_w5(const device uchar* p, bool aligned16, uint align_ctrl,
                      thread uint& w0, thread uint& w1, thread uint& w2, thread uint& w3, thread uint& w4) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) {
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3]; w4 = wp[4];
        } else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4], f = wp[5];
            w0 = (a >> sh) | (b << rsh); w1 = (b >> sh) | (c << rsh);
            w2 = (c >> sh) | (d << rsh); w3 = (d >> sh) | (e << rsh);
            w4 = (e >> sh) | (f << rsh);
        }
        return;
    }
    w0 = ink_ld_u32_a(p +  0u, aligned16);
    w1 = ink_ld_u32_a(p +  4u, aligned16);
    w2 = ink_ld_u32_a(p +  8u, aligned16);
    w3 = ink_ld_u32_a(p + 12u, aligned16);
    w4 = ink_ld_u32_a(p + 16u, aligned16);
}

__attribute__((always_inline)) inline void ink_ld_w6(const device uchar* p, bool aligned16, uint align_ctrl,
                      thread uint2& p0, thread uint2& p1, thread uint2& p2) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) {
            p0 = uint2(wp[0], wp[1]); p1 = uint2(wp[2], wp[3]); p2 = uint2(wp[4], wp[5]);
        } else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4], f = wp[5], g = wp[6];
            p0 = uint2((a >> sh) | (b << rsh), (b >> sh) | (c << rsh));
            p1 = uint2((c >> sh) | (d << rsh), (d >> sh) | (e << rsh));
            p2 = uint2((e >> sh) | (f << rsh), (f >> sh) | (g << rsh));
        }
        return;
    }
    p0 = ink_ld_u32x2_a(p +  0u, aligned16);
    p1 = ink_ld_u32x2_a(p +  8u, aligned16);
    p2 = ink_ld_u32x2_a(p + 16u, aligned16);
}

__attribute__((always_inline)) inline void ink_ld_w8(const device uchar* p, bool aligned16, uint align_ctrl,
                      thread uint4& u0, thread uint4& u1) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) {
            u0 = uint4(wp[0], wp[1], wp[2], wp[3]);
            u1 = uint4(wp[4], wp[5], wp[6], wp[7]);
        } else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3];
            const uint e = wp[4], f = wp[5], g = wp[6], h = wp[7], j = wp[8];
            u0 = uint4((a >> sh) | (b << rsh), (b >> sh) | (c << rsh),
                       (c >> sh) | (d << rsh), (d >> sh) | (e << rsh));
            u1 = uint4((e >> sh) | (f << rsh), (f >> sh) | (g << rsh),
                       (g >> sh) | (h << rsh), (h >> sh) | (j << rsh));
        }
        return;
    }
    u0 = ink_ld_u32x4_a(p +  0u, aligned16);
    u1 = ink_ld_u32x4_a(p + 16u, aligned16);
}

// Fast zero-alloca 32-element Q3/Q4/Q5/Q6 bitwise FP16 dequant helpers (0x64006400u trick).
__attribute__((always_inline)) inline void ink_dequant32_q3_h2(
    uint w0, uint w1, uint w2, half2 sc2, half2 bi2, threadgroup half4* dst
) {
    const uint c0 = w0;
    const uint c1 = (w0 >> 24u) | (w1 << 8u);
    const uint c2 = (w1 >> 16u) | (w2 << 16u);
    const uint c3 = w2 >> 8u;
    #define INK_Q3_8(V, D) do { \
        const uint _v = (V); \
        const half2 _h0 = fma(as_type<half2>(((_v & 7u) | ((_v & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _v1 = _v >> 6u; \
        const half2 _h1 = fma(as_type<half2>(((_v1 & 7u) | ((_v1 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _v2 = _v >> 12u; \
        const half2 _h2 = fma(as_type<half2>(((_v2 & 7u) | ((_v2 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _v3 = _v >> 18u; \
        const half2 _h3 = fma(as_type<half2>(((_v3 & 7u) | ((_v3 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        (D)[0] = half4(_h0, _h1); \
        (D)[1] = half4(_h2, _h3); \
    } while (0)
    INK_Q3_8(c0, dst + 0u);
    INK_Q3_8(c1, dst + 2u);
    INK_Q3_8(c2, dst + 4u);
    INK_Q3_8(c3, dst + 6u);
    #undef INK_Q3_8
}

__attribute__((always_inline)) inline void ink_dequant32_q4_h2(uint4 uq, half2 sc2, half2 bi2, threadgroup half4* dst) {
    #define INK_Q4_8(U, D) do { \
        const uint _u = (U); \
        const half2 _h0 = fma(as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h1 = fma(as_type<half2>(((_u >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h2 = fma(as_type<half2>(((_u >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h3 = fma(as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        (D)[0] = half4(_h0.x, _h1.x, _h2.x, _h3.x); \
        (D)[1] = half4(_h0.y, _h1.y, _h2.y, _h3.y); \
    } while (0)
    INK_Q4_8(uq.x, dst + 0u);
    INK_Q4_8(uq.y, dst + 2u);
    INK_Q4_8(uq.z, dst + 4u);
    INK_Q4_8(uq.w, dst + 6u);
    #undef INK_Q4_8
}

__attribute__((always_inline)) inline void ink_dequant16_q6_h2(uint w0, uint w1, uint w2, half2 sc2, half2 bi2, threadgroup half4* dst) {
    const uint hi0 = w1 & 0xFFFFu;
    const uint lo1 = (w1 >> 16u) | (w2 << 16u);
    const uint hi1 = w2 >> 16u;
    #define INK_Q6_8(LO, HI, D) do { \
        const uint _l = (LO), _h = (HI); \
        const half2 _a0 = fma(as_type<half2>(((_l & 63u) | ((_l & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _l1 = _l >> 12u; \
        const half2 _a1 = fma(as_type<half2>(((_l1 & 63u) | ((_l1 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _c4 = (_l >> 24u) & 63u, _c5 = ((_l >> 30u) | (_h << 2u)) & 63u; \
        const half2 _a2 = fma(as_type<half2>((_c4 | (_c5 << 16u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const uint _h4 = _h >> 4u; \
        const half2 _a3 = fma(as_type<half2>(((_h4 & 63u) | ((_h4 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        (D)[0] = half4(_a0, _a1); \
        (D)[1] = half4(_a2, _a3); \
    } while (0)
    INK_Q6_8(w0, hi0, dst + 0u);
    INK_Q6_8(lo1, hi1, dst + 2u);
    #undef INK_Q6_8
}

// Zero-alloca fast dequantization of 32 contiguous elements at `k_elem` (mult of 32) into threadgroup half4[8].
__attribute__((always_inline)) inline void ink_dequant32_to_tg(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned16, uint align_ctrl, threadgroup half4* dst
) {
    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_BF16) {
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint4 v = ink_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
            dst[i * 2u + 0u] = clamp_f16x4(float4(as_type<float>(v.x << 16u), as_type<float>(v.x & 0xFFFF0000u),
                                                  as_type<float>(v.y << 16u), as_type<float>(v.y & 0xFFFF0000u)));
            dst[i * 2u + 1u] = clamp_f16x4(float4(as_type<float>(v.z << 16u), as_type<float>(v.z & 0xFFFF0000u),
                                                  as_type<float>(v.w << 16u), as_type<float>(v.w & 0xFFFF0000u)));
        }
        return;
    }
    if (bc == QSCHEME_BITS_F16) {
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint4 v = ink_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
            dst[i * 2u + 0u] = as_type<half4>(v.xy);
            dst[i * 2u + 1u] = as_type<half4>(v.zw);
        }
        return;
    }

    const uint gi = qscheme_group_idx(k_elem, code);
    const float scf = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bif = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));

    if (bc == QSCHEME_BITS_Q3) {
        uint w0, w1, w2;
        ink_ld_w3(row_w + ((ulong(k_elem) * 3ul) >> 3u), aligned16, align_ctrl, w0, w1, w2);
        ink_dequant32_q3_h2(w0, w1, w2, half2(half(scf)), half2(half(bif)), dst);
    } else if (bc == QSCHEME_BITS_Q8) {
        uint4 u0, u1;
        ink_ld_w8(row_w + ulong(k_elem), aligned16, align_ctrl, u0, u1);
        const float4 sc4 = float4(scf), bi4 = float4(bif);
        dst[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
        dst[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
        dst[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
        dst[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
        dst[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
        dst[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
        dst[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
        dst[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
    } else if (bc == QSCHEME_BITS_Q4) {
        const uint4 uq = ink_ld_w4(row_w + (ulong(k_elem) >> 1u), aligned16, align_ctrl);
        ink_dequant32_q4_h2(uq, half2(half(scf)), half2(half(bif)), dst);
    } else if (bc == QSCHEME_BITS_Q6) {
        uint2 p0, p1, p2;
        ink_ld_w6(row_w + ((ulong(k_elem) * 6ul) >> 3u), aligned16, align_ctrl, p0, p1, p2);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        ink_dequant16_q6_h2(p0.x, p0.y, p1.x, sc2, bi2, dst + 0u);
        ink_dequant16_q6_h2(p1.y, p2.x, p2.y, sc2, bi2, dst + 4u);
    } else { // QSCHEME_BITS_Q5
        uint w0, w1, w2, w3, w4;
        ink_ld_w5(row_w + ((ulong(k_elem) * 5ul) >> 3u), aligned16, align_ctrl, w0, w1, w2, w3, w4);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        #define INK_Q5_8(LO, HI, D) do { \
            const uint _l = (LO), _h = (HI); \
            const half2 _a0 = fma(as_type<half2>(((_l & 31u) | ((_l & 0x3E0u) << 11u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const uint _l1 = _l >> 10u; \
            const half2 _a1 = fma(as_type<half2>(((_l1 & 31u) | ((_l1 & 0x3E0u) << 11u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const uint _l2 = _l >> 20u; \
            const half2 _a2 = fma(as_type<half2>(((_l2 & 31u) | ((_l2 & 0x3E0u) << 11u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const uint _c6 = ((_l >> 30u) | (_h << 2u)) & 31u, _c7 = (_h >> 3u) & 31u; \
            const half2 _a3 = fma(as_type<half2>((_c6 | (_c7 << 16u)) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            (D)[0] = half4(_a0, _a1); \
            (D)[1] = half4(_a2, _a3); \
        } while (0)
        INK_Q5_8(w0, w1 & 0xFFu, dst + 0u);
        INK_Q5_8((w1 >> 8u) | (w2 << 24u), (w2 >> 8u) & 0xFFu, dst + 2u);
        INK_Q5_8((w2 >> 16u) | (w3 << 16u), (w3 >> 16u) & 0xFFu, dst + 4u);
        INK_Q5_8((w3 >> 24u) | (w4 << 8u), w4 >> 24u, dst + 6u);
        #undef INK_Q5_8
    }
}

// Always-inlined, low-register (8 scalar floats vs 32!), zero-alloca streaming 32-element dot against 1..4 rows.
__attribute__((always_inline)) inline void ink_dot32_m4_stream(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned16, uint align_ctrl, uint tm,
    const device float4* xp0, const device float4* xp1, const device float4* xp2, const device float4* xp3,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3
) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const bool unq = qscheme_is_unquant(code);

    #define INK_S4(QV, IDX) do { \
        const float4 _q = (QV); \
        const float4 _v0 = xp0[(IDX)]; d0 += dot(_q, _v0); if (!unq) s0 += (_v0.x + _v0.y) + (_v0.z + _v0.w); \
        if (tm > 1u) { const float4 _v1 = xp1[(IDX)]; d1 += dot(_q, _v1); if (!unq) s1 += (_v1.x + _v1.y) + (_v1.z + _v1.w); } \
        if (tm > 2u) { const float4 _v2 = xp2[(IDX)]; d2 += dot(_q, _v2); if (!unq) s2 += (_v2.x + _v2.y) + (_v2.z + _v2.w); } \
        if (tm > 3u) { const float4 _v3 = xp3[(IDX)]; d3 += dot(_q, _v3); if (!unq) s3 += (_v3.x + _v3.y) + (_v3.z + _v3.w); } \
    } while (0)

    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_Q8) {
        uint4 u0, u1;
        ink_ld_w8(row_w + ulong(k_elem), aligned16, align_ctrl, u0, u1);
        INK_S4(float4(as_type<uchar4>(u0.x)), 0u);
        INK_S4(float4(as_type<uchar4>(u0.y)), 1u);
        INK_S4(float4(as_type<uchar4>(u0.z)), 2u);
        INK_S4(float4(as_type<uchar4>(u0.w)), 3u);
        INK_S4(float4(as_type<uchar4>(u1.x)), 4u);
        INK_S4(float4(as_type<uchar4>(u1.y)), 5u);
        INK_S4(float4(as_type<uchar4>(u1.z)), 6u);
        INK_S4(float4(as_type<uchar4>(u1.w)), 7u);
    } else if (bc == QSCHEME_BITS_Q3) {
        uint w0, w1, w2;
        ink_ld_w3(row_w + ((ulong(k_elem) * 3ul) >> 3u), aligned16, align_ctrl, w0, w1, w2);
        #define INK_Q3_S8(V, BASE) do { \
            const uint _v = (V); \
            const half2 _h0 = as_type<half2>(((_v & 7u) | ((_v & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _v1 = _v >> 6u; \
            const half2 _h1 = as_type<half2>(((_v1 & 7u) | ((_v1 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_S4(float4(_h0.x, _h0.y, _h1.x, _h1.y), (BASE)); \
            const uint _v2 = _v >> 12u; \
            const half2 _h2 = as_type<half2>(((_v2 & 7u) | ((_v2 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _v3 = _v >> 18u; \
            const half2 _h3 = as_type<half2>(((_v3 & 7u) | ((_v3 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_S4(float4(_h2.x, _h2.y, _h3.x, _h3.y), (BASE) + 1u); \
        } while (0)
        INK_Q3_S8(w0, 0u);
        INK_Q3_S8((w0 >> 24u) | (w1 << 8u), 2u);
        INK_Q3_S8((w1 >> 16u) | (w2 << 16u), 4u);
        INK_Q3_S8(w2 >> 8u, 6u);
        #undef INK_Q3_S8
    } else if (bc == QSCHEME_BITS_Q6) {
        uint2 p0, p1, p2;
        ink_ld_w6(row_w + ((ulong(k_elem) * 6ul) >> 3u), aligned16, align_ctrl, p0, p1, p2);
        #define INK_Q6_S8(LO, HI, BASE) do { \
            const uint _l = (LO), _h = (HI); \
            const half2 _a0 = as_type<half2>(((_l & 63u) | ((_l & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            const uint _l1 = _l >> 12u; \
            const half2 _a1 = as_type<half2>(((_l1 & 63u) | ((_l1 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            INK_S4(float4(_a0.x, _a0.y, _a1.x, _a1.y), (BASE) + 0u); \
            const uint _c4 = (_l >> 24u) & 63u, _c5 = ((_l >> 30u) | (_h << 2u)) & 63u; \
            const half2 _a2 = as_type<half2>((_c4 | (_c5 << 16u)) | 0x64006400u) - half2(1024.0h); \
            const uint _h4 = _h >> 4u; \
            const half2 _a3 = as_type<half2>(((_h4 & 63u) | ((_h4 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            INK_S4(float4(_a2.x, _a2.y, _a3.x, _a3.y), (BASE) + 1u); \
        } while (0)
        INK_Q6_S8(p0.x, p0.y & 0xFFFFu, 0u);
        INK_Q6_S8((p0.y >> 16u) | (p1.x << 16u), p1.x >> 16u, 2u);
        INK_Q6_S8(p1.y, p2.x & 0xFFFFu, 4u);
        INK_Q6_S8((p2.x >> 16u) | (p2.y << 16u), p2.y >> 16u, 6u);
        #undef INK_Q6_S8
    } else if (bc == QSCHEME_BITS_Q4) {
        const uint4 uq = ink_ld_w4(row_w + (ulong(k_elem) >> 1u), aligned16, align_ctrl);
        #define INK_Q4_S8(U, BASE) do { \
            const uint _u = (U); \
            const half2 _h0 = as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h1 = as_type<half2>(((_u >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h2 = as_type<half2>(((_u >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h3 = as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            INK_S4(float4(_h0.x, _h1.x, _h2.x, _h3.x), (BASE) + 0u); \
            INK_S4(float4(_h0.y, _h1.y, _h2.y, _h3.y), (BASE) + 1u); \
        } while (0)
        INK_Q4_S8(uq.x, 0u);
        INK_Q4_S8(uq.y, 2u);
        INK_Q4_S8(uq.z, 4u);
        INK_Q4_S8(uq.w, 6u);
        #undef INK_Q4_S8
    } else if (bc == QSCHEME_BITS_Q5) {
        uint w0, w1, w2, w3, w4;
        ink_ld_w5(row_w + ((ulong(k_elem) * 5ul) >> 3u), aligned16, align_ctrl, w0, w1, w2, w3, w4);
        #define INK_Q5_S8(LO, HI, BASE) do { \
            const uint _l = (LO), _h = (HI); \
            INK_S4(float4(float(_l & 31u), float((_l >> 5u) & 31u), float((_l >> 10u) & 31u), float((_l >> 15u) & 31u)), (BASE) + 0u); \
            INK_S4(float4(float((_l >> 20u) & 31u), float((_l >> 25u) & 31u), float(((_l >> 30u) | (_h << 2u)) & 31u), float((_h >> 3u) & 31u)), (BASE) + 1u); \
        } while (0)
        INK_Q5_S8(w0, w1 & 0xFFu, 0u);
        INK_Q5_S8((w1 >> 8u) | (w2 << 24u), (w2 >> 8u) & 0xFFu, 2u);
        INK_Q5_S8((w2 >> 16u) | (w3 << 16u), (w3 >> 16u) & 0xFFu, 4u);
        INK_Q5_S8((w3 >> 24u) | (w4 << 8u), w4 >> 24u, 6u);
        #undef INK_Q5_S8
    } else if (bc == QSCHEME_BITS_BF16) {
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint4 v = ink_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
            INK_S4(float4(as_type<float>(v.x << 16u), as_type<float>(v.x & 0xFFFF0000u),
                          as_type<float>(v.y << 16u), as_type<float>(v.y & 0xFFFF0000u)), i * 2u + 0u);
            INK_S4(float4(as_type<float>(v.z << 16u), as_type<float>(v.z & 0xFFFF0000u),
                          as_type<float>(v.w << 16u), as_type<float>(v.w & 0xFFFF0000u)), i * 2u + 1u);
        }
    } else { // QSCHEME_BITS_F16
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint4 v = ink_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
            INK_S4(float4(as_type<half4>(v.xy)), i * 2u + 0u);
            INK_S4(float4(as_type<half4>(v.zw)), i * 2u + 1u);
        }
    }
    #undef INK_S4

    if (unq) {
        a0 += d0;
        if (tm > 1u) a1 += d1;
        if (tm > 2u) a2 += d2;
        if (tm > 3u) a3 += d3;
    } else {
        const uint gi = qscheme_group_idx(k_elem, code);
        const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
        const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
        a0 = fma(sc, d0, fma(bi, s0, a0));
        if (tm > 1u) a1 = fma(sc, d1, fma(bi, s1, a1));
        if (tm > 2u) a2 = fma(sc, d2, fma(bi, s2, a2));
        if (tm > 3u) a3 = fma(sc, d3, fma(bi, s3, a3));
    }
}

// Single-row always-inlined specialization with parallel float4 FMA ILP (only 8 float regs!).
__attribute__((always_inline)) inline float ink_dot32_m1_stream(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned16, uint align_ctrl, const device float4* xp
) {
    float4 d0 = float4(0.0f), s0 = float4(0.0f);
    const bool unq = qscheme_is_unquant(code);
    #define INK_M1_S4(QV, IDX) do { \
        const float4 _v = xp[(IDX)]; \
        d0 = fma((QV), _v, d0); \
        if (!unq) s0 += _v; \
    } while (0)

    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_Q8) {
        uint4 u0, u1;
        ink_ld_w8(row_w + ulong(k_elem), aligned16, align_ctrl, u0, u1);
        INK_M1_S4(float4(as_type<uchar4>(u0.x)), 0u);
        INK_M1_S4(float4(as_type<uchar4>(u0.y)), 1u);
        INK_M1_S4(float4(as_type<uchar4>(u0.z)), 2u);
        INK_M1_S4(float4(as_type<uchar4>(u0.w)), 3u);
        INK_M1_S4(float4(as_type<uchar4>(u1.x)), 4u);
        INK_M1_S4(float4(as_type<uchar4>(u1.y)), 5u);
        INK_M1_S4(float4(as_type<uchar4>(u1.z)), 6u);
        INK_M1_S4(float4(as_type<uchar4>(u1.w)), 7u);
    } else if (bc == QSCHEME_BITS_Q3) {
        uint w0, w1, w2;
        ink_ld_w3(row_w + ((ulong(k_elem) * 3ul) >> 3u), aligned16, align_ctrl, w0, w1, w2);
        #define INK_M1_Q3(V, BASE) do { \
            const uint _v = (V); \
            const half2 _h0 = as_type<half2>(((_v & 7u) | ((_v & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _v1 = _v >> 6u; \
            const half2 _h1 = as_type<half2>(((_v1 & 7u) | ((_v1 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_M1_S4(float4(_h0.x, _h0.y, _h1.x, _h1.y), (BASE)); \
            const uint _v2 = _v >> 12u; \
            const half2 _h2 = as_type<half2>(((_v2 & 7u) | ((_v2 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _v3 = _v >> 18u; \
            const half2 _h3 = as_type<half2>(((_v3 & 7u) | ((_v3 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_M1_S4(float4(_h2.x, _h2.y, _h3.x, _h3.y), (BASE) + 1u); \
        } while (0)
        INK_M1_Q3(w0, 0u);
        INK_M1_Q3((w0 >> 24u) | (w1 << 8u), 2u);
        INK_M1_Q3((w1 >> 16u) | (w2 << 16u), 4u);
        INK_M1_Q3(w2 >> 8u, 6u);
        #undef INK_M1_Q3
    } else if (bc == QSCHEME_BITS_Q6) {
        uint2 p0, p1, p2;
        ink_ld_w6(row_w + ((ulong(k_elem) * 6ul) >> 3u), aligned16, align_ctrl, p0, p1, p2);
        #define INK_M1_Q6(LO, HI, BASE) do { \
            const uint _l = (LO), _h = (HI); \
            const half2 _a0 = as_type<half2>(((_l & 63u) | ((_l & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            const uint _l1 = _l >> 12u; \
            const half2 _a1 = as_type<half2>(((_l1 & 63u) | ((_l1 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            INK_M1_S4(float4(_a0.x, _a0.y, _a1.x, _a1.y), (BASE) + 0u); \
            const uint _c4 = (_l >> 24u) & 63u, _c5 = ((_l >> 30u) | (_h << 2u)) & 63u; \
            const half2 _a2 = as_type<half2>((_c4 | (_c5 << 16u)) | 0x64006400u) - half2(1024.0h); \
            const uint _h4 = _h >> 4u; \
            const half2 _a3 = as_type<half2>(((_h4 & 63u) | ((_h4 & 0xFC0u) << 10u)) | 0x64006400u) - half2(1024.0h); \
            INK_M1_S4(float4(_a2.x, _a2.y, _a3.x, _a3.y), (BASE) + 1u); \
        } while (0)
        INK_M1_Q6(p0.x, p0.y & 0xFFFFu, 0u);
        INK_M1_Q6((p0.y >> 16u) | (p1.x << 16u), p1.x >> 16u, 2u);
        INK_M1_Q6(p1.y, p2.x & 0xFFFFu, 4u);
        INK_M1_Q6((p2.x >> 16u) | (p2.y << 16u), p2.y >> 16u, 6u);
        #undef INK_M1_Q6
    } else if (bc == QSCHEME_BITS_Q4) {
        const uint4 uq = ink_ld_w4(row_w + (ulong(k_elem) >> 1u), aligned16, align_ctrl);
        #define INK_M1_Q4(U, BASE) do { \
            const uint _u = (U); \
            const half2 _h0 = as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h1 = as_type<half2>(((_u >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h2 = as_type<half2>(((_u >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            const half2 _h3 = as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h); \
            INK_M1_S4(float4(_h0.x, _h1.x, _h2.x, _h3.x), (BASE) + 0u); \
            INK_M1_S4(float4(_h0.y, _h1.y, _h2.y, _h3.y), (BASE) + 1u); \
        } while (0)
        INK_M1_Q4(uq.x, 0u);
        INK_M1_Q4(uq.y, 2u);
        INK_M1_Q4(uq.z, 4u);
        INK_M1_Q4(uq.w, 6u);
        #undef INK_M1_Q4
    } else {
        float a0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        ink_dot32_m4_stream(row_w, row_s, row_b, k_elem, code, aligned16, align_ctrl, 1u,
                            xp, xp, xp, xp, a0, d1, d2, d3);
        return a0;
    }
    #undef INK_M1_S4

    const float rv = (d0.x + d0.y) + (d0.z + d0.w);
    if (unq) return rv;
    const uint gi = qscheme_group_idx(k_elem, code);
    const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    return fma(sc, rv, bi * ((s0.x + s0.y) + (s0.z + s0.w)));
}

// Always-inlined, low-register (12 scalar floats vs 48!) dual-row (gate + up) streaming 32-element dot against 1..4 rows.
__attribute__((always_inline)) inline void ink_dot32_m4_pair_stream(
    const device uchar* wg, const device uchar* sg, const device uchar* bg,
    const device uchar* wu, const device uchar* su, const device uchar* bu,
    uint k_elem, uint code, bool aligned16, uint align_ctrl, uint tm,
    const device float4* xp0, const device float4* xp1, const device float4* xp2, const device float4* xp3,
    thread float& ga0, thread float& ga1, thread float& ga2, thread float& ga3,
    thread float& ua0, thread float& ua1, thread float& ua2, thread float& ua3
) {
    // Fast paired Q3 path: reads xp ONCE for both gate and up, only 12 scalar float regs (4x less reg pressure!).
    if (qscheme_bits_code(code) == QSCHEME_BITS_Q3) {
        uint g0, g1, g2, u0, u1, u2;
        const ulong boff = (ulong(k_elem) * 3ul) >> 3u;
        ink_ld_w3(wg + boff, aligned16, align_ctrl, g0, g1, g2);
        ink_ld_w3(wu + boff, aligned16, align_ctrl, u0, u1, u2);
        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
        float s0  = 0.0f, s1  = 0.0f, s2  = 0.0f, s3  = 0.0f;

        #define INK_P4(QG, QU, IDX) do { \
            const float4 _qg = (QG), _qu = (QU); \
            const float4 _v0 = xp0[(IDX)]; dg0 += dot(_qg, _v0); du0 += dot(_qu, _v0); s0 += (_v0.x + _v0.y) + (_v0.z + _v0.w); \
            if (tm > 1u) { const float4 _v1 = xp1[(IDX)]; dg1 += dot(_qg, _v1); du1 += dot(_qu, _v1); s1 += (_v1.x + _v1.y) + (_v1.z + _v1.w); } \
            if (tm > 2u) { const float4 _v2 = xp2[(IDX)]; dg2 += dot(_qg, _v2); du2 += dot(_qu, _v2); s2 += (_v2.x + _v2.y) + (_v2.z + _v2.w); } \
            if (tm > 3u) { const float4 _v3 = xp3[(IDX)]; dg3 += dot(_qg, _v3); du3 += dot(_qu, _v3); s3 += (_v3.x + _v3.y) + (_v3.z + _v3.w); } \
        } while (0)
        #define INK_PQ3_8(VG, VU, BASE) do { \
            const uint _vg = (VG), _vu = (VU); \
            const half2 _gh0 = as_type<half2>(((_vg & 7u) | ((_vg & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const half2 _uh0 = as_type<half2>(((_vu & 7u) | ((_vu & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _vg1 = _vg >> 6u, _vu1 = _vu >> 6u; \
            const half2 _gh1 = as_type<half2>(((_vg1 & 7u) | ((_vg1 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const half2 _uh1 = as_type<half2>(((_vu1 & 7u) | ((_vu1 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_P4(float4(_gh0.x, _gh0.y, _gh1.x, _gh1.y), float4(_uh0.x, _uh0.y, _uh1.x, _uh1.y), (BASE)); \
            const uint _vg2 = _vg >> 12u, _vu2 = _vu >> 12u; \
            const half2 _gh2 = as_type<half2>(((_vg2 & 7u) | ((_vg2 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const half2 _uh2 = as_type<half2>(((_vu2 & 7u) | ((_vu2 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const uint _vg3 = _vg >> 18u, _vu3 = _vu >> 18u; \
            const half2 _gh3 = as_type<half2>(((_vg3 & 7u) | ((_vg3 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            const half2 _uh3 = as_type<half2>(((_vu3 & 7u) | ((_vu3 & 0x38u) << 13u)) | 0x64006400u) - half2(1024.0h); \
            INK_P4(float4(_gh2.x, _gh2.y, _gh3.x, _gh3.y), float4(_uh2.x, _uh2.y, _uh3.x, _uh3.y), (BASE) + 1u); \
        } while (0)
        INK_PQ3_8(g0, u0, 0u);
        INK_PQ3_8((g0 >> 24u) | (g1 << 8u), (u0 >> 24u) | (u1 << 8u), 2u);
        INK_PQ3_8((g1 >> 16u) | (g2 << 16u), (u1 >> 16u) | (u2 << 16u), 4u);
        INK_PQ3_8(g2 >> 8u, u2 >> 8u, 6u);
        #undef INK_PQ3_8
        #undef INK_P4

        const uint gi = qscheme_group_idx(k_elem, code);
        const float scg = tfc_bf16f(tfc_ld_u16_b(sg + ulong(gi) * 2ul));
        const float big = tfc_bf16f(tfc_ld_u16_b(bg + ulong(gi) * 2ul));
        const float scu = tfc_bf16f(tfc_ld_u16_b(su + ulong(gi) * 2ul));
        const float biu = tfc_bf16f(tfc_ld_u16_b(bu + ulong(gi) * 2ul));
        ga0 = fma(scg, dg0, fma(big, s0, ga0));
        ua0 = fma(scu, du0, fma(biu, s0, ua0));
        if (tm > 1u) { ga1 = fma(scg, dg1, fma(big, s1, ga1)); ua1 = fma(scu, du1, fma(biu, s1, ua1)); }
        if (tm > 2u) { ga2 = fma(scg, dg2, fma(big, s2, ga2)); ua2 = fma(scu, du2, fma(biu, s2, ua2)); }
        if (tm > 3u) { ga3 = fma(scg, dg3, fma(big, s3, ga3)); ua3 = fma(scu, du3, fma(biu, s3, ua3)); }
        return;
    }
    ink_dot32_m4_stream(wg, sg, bg, k_elem, code, aligned16, align_ctrl, tm, xp0, xp1, xp2, xp3, ga0, ga1, ga2, ga3);
    ink_dot32_m4_stream(wu, su, bu, k_elem, code, aligned16, align_ctrl, tm, xp0, xp1, xp2, xp3, ua0, ua1, ua2, ua3);
}

inline uint2 ink_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

inline bool ink_is_finite(float x) {
    return is_finite_f32(x);
}

// tanh for fast-math builds, where tanh(x) may be evaluated as (exp(2x)-1)/(exp(2x)+1) and gives
// inf/inf = NaN once exp(2x) overflows (|x| > 44.36). tanh(x) is +-1.0f in FP32 for |x| >= 15, so the clamp is safe.
inline float safe_tanh(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

// OCP FP4 E2M1 -> float, building the IEEE bits directly with no table. Reads bits 0..3 of c only.
inline float fp4_e2m1_to_f32(uint c) {
    uint mag = c & 7u;
    uint body = (mag >= 2u) ? (0x3F000000u + (mag << 22)) : (mag * 0x3F000000u);
    return as_type<float>(((c & 8u) << 28) | body);
}

// OCP FP8 E4M3FN -> float, building the IEEE bits directly. The NaN code (e = 15, m = 7) is not special-cased.
inline float fp8_e4m3_to_f32(uchar bits) {
    uint s = uint(bits & 0x80u) << 24;
    uint e = (bits >> 3) & 0x0Fu;
    uint m = bits & 0x07u;
    uint body = (e == 0u) ? as_type<uint>(float(m) * 0.001953125f)
                          : (((e + 120u) << 23) | (m << 20));
    return as_type<float>(s | body);
}

inline float e8m0_to_f32(uchar bits) {
    return (bits == 0u) ? ldexp(1.0f, -127) : as_type<float>(uint(bits) << 23);
}

inline float ink_dot_fp4x16(uint2 q, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint q0 = q.x, q1 = q.y;
    float d = 0.0f;
    d = fma(fp4_e2m1_to_f32(q0),        x0.x, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 4),   x0.y, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 8),   x0.z, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 12),  x0.w, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 16),  x1.x, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 20),  x1.y, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 24),  x1.z, d);
    d = fma(fp4_e2m1_to_f32(q0 >> 28),  x1.w, d);
    d = fma(fp4_e2m1_to_f32(q1),        x2.x, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 4),   x2.y, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 8),   x2.z, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 12),  x2.w, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 16),  x3.x, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 20),  x3.y, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 24),  x3.z, d);
    d = fma(fp4_e2m1_to_f32(q1 >> 28),  x3.w, d);
    return d;
}

inline float ink_dot_fp8x8(uint2 q, float4 x0, float4 x1) {
    uint q0 = q.x, q1 = q.y;
    float d = 0.0f;
    d = fma(fp8_e4m3_to_f32(uchar(q0)),        x0.x, d);
    d = fma(fp8_e4m3_to_f32(uchar(q0 >> 8)),   x0.y, d);
    d = fma(fp8_e4m3_to_f32(uchar(q0 >> 16)),  x0.z, d);
    d = fma(fp8_e4m3_to_f32(uchar(q0 >> 24)),  x0.w, d);
    d = fma(fp8_e4m3_to_f32(uchar(q1)),        x1.x, d);
    d = fma(fp8_e4m3_to_f32(uchar(q1 >> 8)),   x1.y, d);
    d = fma(fp8_e4m3_to_f32(uchar(q1 >> 16)),  x1.z, d);
    d = fma(fp8_e4m3_to_f32(uchar(q1 >> 24)),  x1.w, d);
    return d;
}

// ============================================================================
// Embedding lookup + RMSNorm (BF16 embedding)
// ============================================================================

struct InkEmbedParams {
    uint  M;
    uint  D;
    float eps;
    uint  V;
};

kernel void inkling_embed_bf16_norm(
    const device uchar*  embed_w [[buffer(0)]],
    const device uchar*  norm_w  [[buffer(1)]],
    const device int*    ids     [[buffer(2)]],
    device float*        out     [[buffer(3)]],
    constant InkEmbedParams& p   [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    uint raw_tok = uint(ids[row]);
    uint tok = (raw_tok < p.V) ? raw_tok : 0u;
    const ulong src_base = (ulong)tok * p.D;
    device float* dst = out + (ulong)row * p.D;

    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = ink_load_bf16(embed_w, src_base + i);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_sum[32];
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) s_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = tg_size >> 5;
        float tot = (lane < nsg) ? s_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_sum[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_sum[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        dst[i] = ink_load_bf16(embed_w, src_base + i) * inv_rms * ink_load_bf16(norm_w, i);
    }
}

// ============================================================================
// Block attention residual and cross-pass message read
//    closed:  [max_blocks, max_M, D] (slots 0..n_closed-1 valid)
//    partial: [M, D] (appended as slot n_closed, or unused if use_partial==0)
//    queries: [n_q, D] (f32)
//    out:     [n_q, M, D] (f32)
//    Each state is RMS-normalized without a weight and dotted with the query. The scores are softmaxed
//    over the states and weight a sum of the normalized states (attn_res_normalize_values=true).
// ============================================================================

struct AttnResParams {
    uint  M;
    uint  D;
    uint  n_closed;    // number of states in closed buffer
    uint  use_partial; // 1 = append partial as last state; 0 = only closed[0..n_closed-1]
    uint  n_q;         // 1, 3, or 4
    uint  closed_stride; // stride in floats between block slots (max_M * D)
    float eps;
    float scale;       // 1 / sqrt(D)
};

kernel void inkling_attn_res_unified(
    const device float*  closed  [[buffer(0)]],
    const device float*  partial [[buffer(1)]],
    const device float*  queries [[buffer(2)]],
    device float*        out     [[buffer(3)]],
    constant AttnResParams& p    [[buffer(4)]],
    const device uchar*  norm_w  [[buffer(5), function_constant(FC_INK_NORM1)]],
    uint  row                    [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_position_in_threadgroup]],
    uint  tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint n_states = FC_INK_NORM1 ? (p.n_closed + 1u) : (p.n_closed + p.use_partial);
    const uint n_q      = FC_INK_NORM1 ? 1u : p.n_q;
    const uint sg       = tid >> 5u;
    const uint lane     = tid & 31u;
    const uint nsg      = tg_size >> 5u;

    threadgroup float s_sq[8][16];
    threadgroup float s_dot[4][8][16];
    threadgroup float weights[4][8]; // [qi][s] = softmax_weight * inv_rms_s[s]

    // 1) Single-pass vectorized float4 RMS + query dots across all states (2 barriers total).
    const uint D4 = p.D >> 2u;
    for (uint s = 0u; s < n_states; ++s) {
        const device float4* sp4 = (const device float4*)((s < p.n_closed)
            ? (closed + (ulong)s * p.closed_stride + (ulong)row * p.D)
            : (partial + (ulong)row * p.D));
        float4 sq4 = float4(0.0f);
        float4 d0_4 = float4(0.0f), d1_4 = float4(0.0f), d2_4 = float4(0.0f), d3_4 = float4(0.0f);
        for (uint i4 = tid; i4 < D4; i4 += tg_size) {
            const float4 v = sp4[i4];
            const uint i = i4 << 2u;
            sq4 = fma(v, v, sq4);
            const float4 q0 = float4(queries[i], queries[i + 1u], queries[i + 2u], queries[i + 3u]);
            d0_4 = fma(q0, v, d0_4);
            if (!FC_INK_NORM1) {
                if (n_q > 1u) {
                    const ulong o1 = 1ul * p.D + i;
                    d1_4 = fma(float4(queries[o1], queries[o1 + 1u], queries[o1 + 2u], queries[o1 + 3u]), v, d1_4);
                }
                if (n_q > 2u) {
                    const ulong o2 = 2ul * p.D + i;
                    d2_4 = fma(float4(queries[o2], queries[o2 + 1u], queries[o2 + 2u], queries[o2 + 3u]), v, d2_4);
                }
                if (n_q > 3u) {
                    const ulong o3 = 3ul * p.D + i;
                    d3_4 = fma(float4(queries[o3], queries[o3 + 1u], queries[o3 + 2u], queries[o3 + 3u]), v, d3_4);
                }
            }
        }
        const float sq = simd_sum((sq4.x + sq4.y) + (sq4.z + sq4.w));
        const float d0 = simd_sum((d0_4.x + d0_4.y) + (d0_4.z + d0_4.w));
        float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (!FC_INK_NORM1) {
            if (n_q > 1u) d1 = simd_sum((d1_4.x + d1_4.y) + (d1_4.z + d1_4.w));
            if (n_q > 2u) d2 = simd_sum((d2_4.x + d2_4.y) + (d2_4.z + d2_4.w));
            if (n_q > 3u) d3 = simd_sum((d3_4.x + d3_4.y) + (d3_4.z + d3_4.w));
        }
        if (lane == 0u) {
            s_sq[s][sg] = sq;
            s_dot[0][s][sg] = d0;
            if (!FC_INK_NORM1) {
                if (n_q > 1u) s_dot[1][s][sg] = d1;
                if (n_q > 2u) s_dot[2][s][sg] = d2;
                if (n_q > 3u) s_dot[3][s][sg] = d3;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float ir[8];
        for (uint s = 0u; s < n_states; ++s) {
            const float tot = simd_sum((lane < nsg) ? s_sq[s][lane] : 0.0f);
            ir[s] = rsqrt(tot / float(p.D) + p.eps);
        }
        for (uint qi = 0u; qi < n_q; ++qi) {
            float sc_s[8];
            float m = -INFINITY;
            for (uint s = 0u; s < n_states; ++s) {
                const float d = simd_sum((lane < nsg) ? s_dot[qi][s][lane] : 0.0f);
                const float w = d * ir[s] * p.scale;
                sc_s[s] = w;
                m = max(m, w);
            }
            if (lane == 0u) {
                float sum = 0.0f;
                for (uint s = 0u; s < n_states; ++s) {
                    sc_s[s] = exp(sc_s[s] - m);
                    sum += sc_s[s];
                }
                const float inv = 1.0f / sum;
                for (uint s = 0u; s < n_states; ++s) {
                    weights[qi][s] = sc_s[s] * inv * ir[s];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Vectorized float4 weighted sum across states (+ RMSNorm when FC_INK_NORM1).
    if (FC_INK_NORM1) {
        device float4* op4 = (device float4*)(out + (ulong)row * p.D);
        float4 lv[4];
        float4 out_sq4 = float4(0.0f);
        uint idx_k = 0u;
        for (uint i4 = tid; i4 < D4; i4 += tg_size) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < n_states; ++s) {
                const device float4* sp4 = (const device float4*)((s < p.n_closed)
                    ? (closed + (ulong)s * p.closed_stride + (ulong)row * p.D)
                    : (partial + (ulong)row * p.D));
                acc = fma(float4(weights[0][s]), sp4[i4], acc);
            }
            lv[idx_k++] = acc;
            out_sq4 = fma(acc, acc, out_sq4);
        }
        const float out_sq = simd_sum((out_sq4.x + out_sq4.y) + (out_sq4.z + out_sq4.w));
        if (lane == 0u) s_sq[0][sg] = out_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = simd_sum((lane < nsg) ? s_sq[0][lane] : 0.0f);
            if (lane == 0u) s_sq[0][0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 inv_out = float4(s_sq[0][0]);

        idx_k = 0u;
        for (uint i4 = tid; i4 < D4; i4 += tg_size) {
            const uint i = i4 << 2u;
            const float4 nw = float4(ink_load_bf16(norm_w, i + 0u), ink_load_bf16(norm_w, i + 1u),
                                     ink_load_bf16(norm_w, i + 2u), ink_load_bf16(norm_w, i + 3u));
            op4[i4] = lv[idx_k++] * inv_out * nw;
        }
    } else {
        for (uint i4 = tid; i4 < D4; i4 += tg_size) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (uint s = 0u; s < n_states; ++s) {
                const device float4* sp4 = (const device float4*)((s < p.n_closed)
                    ? (closed + (ulong)s * p.closed_stride + (ulong)row * p.D)
                    : (partial + (ulong)row * p.D));
                const float4 v = sp4[i4];
                a0 = fma(float4(weights[0][s]), v, a0);
                if (n_q > 1u) a1 = fma(float4(weights[1][s]), v, a1);
                if (n_q > 2u) a2 = fma(float4(weights[2][s]), v, a2);
                if (n_q > 3u) a3 = fma(float4(weights[3][s]), v, a3);
            }
            ((device float4*)(out + (0ul * p.M + row) * p.D))[i4] = a0;
            if (n_q > 1u) ((device float4*)(out + (1ul * p.M + row) * p.D))[i4] = a1;
            if (n_q > 2u) ((device float4*)(out + (2ul * p.M + row) * p.D))[i4] = a2;
            if (n_q > 3u) ((device float4*)(out + (3ul * p.M + row) * p.D))[i4] = a3;
        }
    }
}

// ============================================================================
// Loop controller + weighted RMSNorm in one kernel
//    state = down_w @ [rmsnorm(x), rmsnorm(msg)]
//    out   = rmsnorm((1 - tanh(forget_w @ state)) * x + tanh(gain_w @ state) * msg) * norm_w
//    One threadgroup of 256 threads (8 simdgroups) per token row.
// ============================================================================

struct CtrlParams {
    uint  M;
    uint  D;     // 2304
    uint  R;     // 64
    float eps;
    uint  align_a; // aligned-4 control for down_w / forget_w
    uint  align_b; // aligned-4 control for gain_w
};

kernel void inkling_controller_norm_fused(
    const device float*  x        [[buffer(0)]],
    const device float*  msg      [[buffer(1)]],
    const device uchar*  down_w   [[buffer(2)]], // bf16 [64, 4608]
    const device uchar*  forget_w [[buffer(3)]], // bf16 [2304, 64]
    const device uchar*  gain_w   [[buffer(4)]], // bf16 [2304, 64]
    const device uchar*  norm_w   [[buffer(5)]], // bf16 [2304]
    device float*        out      [[buffer(6)]], // f32 [M, 2304]
    constant CtrlParams& p        [[buffer(7)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const device float* xp = x + (ulong)row * p.D;
    const device float* mp = msg + (ulong)row * p.D;
    device float* op = out + (ulong)row * p.D;

    // 1) Stage the normalized x and msg in threadgroup memory as half: 2 * 2304 * 2 = 9,216 bytes.
    threadgroup half s_nx[2304];
    threadgroup half s_nm[2304];
    threadgroup float s_state[64];
    threadgroup float s_red[32];

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint nsg = tg_size >> 5; // 8 simdgroups

    float lx[12], lm[12];
    float sq_x = 0.0f, sq_m = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        float vx = xp[i], vm = mp[i];
        lx[cnt] = vx; lm[cnt] = vm; cnt++;
        sq_x = fma(vx, vx, sq_x);
        sq_m = fma(vm, vm, sq_m);
    }
    sq_x = simd_sum(sq_x);
    sq_m = simd_sum(sq_m);
    if (lane == 0u) { s_red[sg] = sq_x; s_red[16u + sg] = sq_m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tx = simd_sum((lane < nsg) ? s_red[lane] : 0.0f);
        float tm = simd_sum((lane < nsg) ? s_red[16u + lane] : 0.0f);
        if (lane == 0u) {
            s_red[0] = rsqrt(tx / float(p.D) + p.eps);
            s_red[1] = rsqrt(tm / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float irx = s_red[0], irm = s_red[1];

    cnt = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        s_nx[i] = half(lx[cnt] * irx);
        s_nm[i] = half(lm[cnt] * irm);
        cnt++;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) state[64] = down_w[64, 4608] @ [s_nx, s_nm]. Each of the 8 simdgroups computes 8 rows.
    uint twoD = 2u * p.D;
    for (uint r = sg; r < p.R; r += nsg) {
        const ulong wp_base = (ulong)r * twoD;
        float acc = 0.0f;
        for (uint k = lane * 4u; k < p.D; k += 128u) {
            const ulong w1 = wp_base + k;
            acc = fma(ink_load_bf16(down_w, w1 + 0u), float(s_nx[k + 0u]), acc);
            acc = fma(ink_load_bf16(down_w, w1 + 1u), float(s_nx[k + 1u]), acc);
            acc = fma(ink_load_bf16(down_w, w1 + 2u), float(s_nx[k + 2u]), acc);
            acc = fma(ink_load_bf16(down_w, w1 + 3u), float(s_nx[k + 3u]), acc);
            const ulong w2 = wp_base + p.D + k;
            acc = fma(ink_load_bf16(down_w, w2 + 0u), float(s_nm[k + 0u]), acc);
            acc = fma(ink_load_bf16(down_w, w2 + 1u), float(s_nm[k + 1u]), acc);
            acc = fma(ink_load_bf16(down_w, w2 + 2u), float(s_nm[k + 2u]), acc);
            acc = fma(ink_load_bf16(down_w, w2 + 3u), float(s_nm[k + 3u]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) s_state[r] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) Gated output, then RMSNorm.
    float out_sq = 0.0f;
    cnt = 0u;
    const uint r_aligned = p.R & ~3u;
    for (uint d = tid; d < p.D; d += tg_size) {
        const ulong f_base = (ulong)d * p.R;
        float fa = 0.0f, ga = 0.0f;
        for (uint r = 0; r < r_aligned; r += 4u) {
            float st0 = s_state[r + 0u], st1 = s_state[r + 1u];
            float st2 = s_state[r + 2u], st3 = s_state[r + 3u];
            fa = fma(ink_load_bf16(forget_w, f_base + r + 0u), st0, fma(ink_load_bf16(forget_w, f_base + r + 1u), st1,
                 fma(ink_load_bf16(forget_w, f_base + r + 2u), st2, fma(ink_load_bf16(forget_w, f_base + r + 3u), st3, fa))));
            ga = fma(ink_load_bf16(gain_w, f_base + r + 0u), st0, fma(ink_load_bf16(gain_w, f_base + r + 1u), st1,
                 fma(ink_load_bf16(gain_w, f_base + r + 2u), st2, fma(ink_load_bf16(gain_w, f_base + r + 3u), st3, ga))));
        }
        for (uint r = r_aligned; r < p.R; r++) {
            float st = s_state[r];
            fa = fma(ink_load_bf16(forget_w, f_base + r), st, fa);
            ga = fma(ink_load_bf16(gain_w,   f_base + r), st, ga);
        }
        float v = fma(1.0f - safe_tanh(fa), lx[cnt], safe_tanh(ga) * lm[cnt]);
        lx[cnt] = v;
        out_sq = fma(v, v, out_sq);
        cnt++;
    }
    out_sq = simd_sum(out_sq);
    if (lane == 0u) s_red[sg] = out_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_out = s_red[0];

    cnt = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        op[d] = lx[cnt++] * inv_out * ink_load_bf16(norm_w, d);
    }
}

// ============================================================================
// High-occupancy multi-TG / MMA loop controller kernels
//   1) inkling_ctrl_prep:           cat[M, 2*D] = [rmsnorm(x), rmsnorm(msg)]
//   2) inkling_ctrl_down_small:     state[M, R] = cat @ down_w^T  (M <= 8, 64 TGs/tok)
//   3) inkling_ctrl_up_gate_small:  out[M, D] = (1-tanh(F@st))*x + tanh(G@st)*msg (M <= 8, 72 TGs/tok)
//   4) inkling_ctrl_up_gate_tiled:  BM=32, BN=32, BK=64 single-pass MMA (M > 8, 1152 TGs at M=512)
// ============================================================================

kernel void inkling_ctrl_prep(
    const device float*  x       [[buffer(0)]],
    const device float*  msg     [[buffer(1)]],
    device float*        cat_out [[buffer(2)]], // f32 [M, 2*D]
    constant CtrlParams& p       [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D4 = p.D >> 2u;
    const device float4* xp4 = (const device float4*)(x + ulong(row) * p.D);
    const device float4* mp4 = (const device float4*)(msg + ulong(row) * p.D);
    device float4* dst4      = (device float4*)(cat_out + ulong(row) * (2ul * p.D));

    float4 lx[4], lm[4];
    float4 sq_x4 = float4(0.0f), sq_m4 = float4(0.0f);
    uint cnt = 0u;
    for (uint i4 = tid; i4 < D4; i4 += tg_size) {
        const float4 vx = xp4[i4], vm = mp4[i4];
        lx[cnt] = vx; lm[cnt] = vm; ++cnt;
        sq_x4 = fma(vx, vx, sq_x4);
        sq_m4 = fma(vm, vm, sq_m4);
    }
    const float sq_x = simd_sum((sq_x4.x + sq_x4.y) + (sq_x4.z + sq_x4.w));
    const float sq_m = simd_sum((sq_m4.x + sq_m4.y) + (sq_m4.z + sq_m4.w));
    threadgroup float s_red[32];
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = tg_size >> 5u;
    if (lane == 0u) { s_red[sg] = sq_x; s_red[16u + sg] = sq_m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tx = simd_sum((lane < nsg) ? s_red[lane] : 0.0f);
        const float tm = simd_sum((lane < nsg) ? s_red[16u + lane] : 0.0f);
        if (lane == 0u) {
            s_red[0] = rsqrt(tx / float(p.D) + p.eps);
            s_red[1] = rsqrt(tm / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 irx = float4(s_red[0]), irm = float4(s_red[1]);

    cnt = 0u;
    for (uint i4 = tid; i4 < D4; i4 += tg_size) {
        dst4[i4]      = lx[cnt] * irx;
        dst4[D4 + i4] = lm[cnt] * irm;
        ++cnt;
    }
}

// Grid: (R, M, 1), TG: (128, 1, 1) -> 64 TGs/controller at M=1 (192 TGs across 3 attn controllers!).
kernel void inkling_ctrl_down_small(
    const device float*  cat_in    [[buffer(0)]], // f32 [M, 2*D]
    const device uchar*  down_w    [[buffer(1)]], // bf16 [R, 2*D]
    device float*        state_out [[buffer(2)]], // f32 [M, R]
    constant CtrlParams& p         [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint r   = tgid.x;
    const uint row = tgid.y;
    if (r >= p.R || row >= p.M) return;

    const uint twoD = 2u * p.D;
    const device float* cp = cat_in + ulong(row) * twoD;
    const device uchar* wp = down_w + ulong(r) * twoD * 2ul;

    float4 acc = float4(0.0f);
    for (uint k = tid * 4u; k + 4u <= twoD; k += 512u) {
        const float4 xv = *(const device float4*)(cp + k);
        const uint2 u = ink_ld_w2(wp + ulong(k) * 2ul, false, p.align_a);
        const float4 wv = float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                                 as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
        acc = fma(wv, xv, acc);
    }
    float sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < 4u) ? s_sg[lane] : 0.0f);
        if (lane == 0u) state_out[ulong(row) * p.R + r] = tot;
    }
}

// Grid: (ceil_div(D, 32), M, 1), TG: (32, 4, 1) -> 72 TGs/controller at M=1.
kernel void inkling_ctrl_up_gate_small(
    const device float*  x        [[buffer(0)]], // f32 [M, D]
    const device float*  msg      [[buffer(1)]], // f32 [M, D]
    const device float*  state    [[buffer(2)]], // f32 [M, R]
    const device uchar*  forget_w [[buffer(3)]], // bf16 [D, R]
    const device uchar*  gain_w   [[buffer(4)]], // bf16 [D, R]
    device float*        out      [[buffer(5)]], // f32 [M, D]
    constant CtrlParams& p        [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    const uint d0  = (tgid.x * 4u + sg) * 8u;
    if (row >= p.M || d0 >= p.D) return;

    const uint row_sub = lane >> 2u; // 0..7
    const uint hl      = lane & 3u;  // 0..3 -> 4-way split across R (R <= 64, mult of 4)
    const uint d       = d0 + row_sub;

    float fa = 0.0f, ga = 0.0f;
    if (d < p.D) {
        const device float* st = state    + ulong(row) * p.R;
        const device uchar* fw = forget_w + ulong(d) * p.R * 2ul;
        const device uchar* gw = gain_w   + ulong(d) * p.R * 2ul;
        float4 f4 = float4(0.0f), g4 = float4(0.0f);
        for (uint r = hl * 4u; r < p.R; r += 16u) {
            const float4 sv = *(const device float4*)(st + r);
            const uint2 fu = ink_ld_w2(fw + ulong(r) * 2ul, false, p.align_a);
            const uint2 gu = ink_ld_w2(gw + ulong(r) * 2ul, false, p.align_b);
            const float4 fv = float4(as_type<float>(fu.x << 16u), as_type<float>(fu.x & 0xFFFF0000u),
                                     as_type<float>(fu.y << 16u), as_type<float>(fu.y & 0xFFFF0000u));
            const float4 gv = float4(as_type<float>(gu.x << 16u), as_type<float>(gu.x & 0xFFFF0000u),
                                     as_type<float>(gu.y << 16u), as_type<float>(gu.y & 0xFFFF0000u));
            f4 = fma(fv, sv, f4);
            g4 = fma(gv, sv, g4);
        }
        fa = (f4.x + f4.y) + (f4.z + f4.w);
        ga = (g4.x + g4.y) + (g4.z + g4.w);
    }
    fa += simd_shuffle_xor(fa, 2u); fa += simd_shuffle_xor(fa, 1u);
    ga += simd_shuffle_xor(ga, 2u); ga += simd_shuffle_xor(ga, 1u);
    if (hl == 0u && d < p.D) {
        const ulong idx = ulong(row) * p.D + d;
        out[idx] = fma(1.0f - safe_tanh(fa), x[idx], safe_tanh(ga) * msg[idx]);
    }
}

// Single-shot MMA (BM=32, BN=32, BK=64) for prefill (M > 8, R <= 64): ZERO K-loop barriers, 12 KiB TG mem!
// Grid: (ceil_div(D, 32), ceil_div(M, 32), 1), TG: (128, 1, 1)
kernel void inkling_ctrl_up_gate_tiled(
    const device float*  x        [[buffer(0)]],
    const device float*  msg      [[buffer(1)]],
    const device float*  state    [[buffer(2)]], // f32 [M, R]
    const device uchar*  forget_w [[buffer(3)]], // bf16 [D, R]
    const device uchar*  gain_w   [[buffer(4)]], // bf16 [D, R]
    device float*        out      [[buffer(5)]], // f32 [M, D]
    constant CtrlParams& p        [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.D) return;

    alignas(16) threadgroup half sS[32][64]; // 4,096 B
    alignas(16) threadgroup half sF[32][64]; // 4,096 B
    alignas(16) threadgroup half sG[32][64]; // 4,096 B

    const uint r_loc = tid >> 2u;        // 0..31
    const uint c_blk = (tid & 3u) * 16u; // 0, 16, 32, 48
    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;

    threadgroup half4* ss_dst = (threadgroup half4*)(&sS[r_loc][c_blk]);
    if (gm_ld < p.M && c_blk < p.R) {
        const device float* sp = state + ulong(gm_ld) * p.R + c_blk;
        if (c_blk + 16u <= p.R) {
            const device float4* s4 = (const device float4*)sp;
            ss_dst[0] = clamp_f16x4(s4[0]); ss_dst[1] = clamp_f16x4(s4[1]);
            ss_dst[2] = clamp_f16x4(s4[2]); ss_dst[3] = clamp_f16x4(s4[3]);
        } else {
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint cb = c_blk + q * 4u;
                ss_dst[q] = clamp_f16x4(float4(
                    (cb + 0u < p.R) ? sp[q * 4u + 0u] : 0.0f, (cb + 1u < p.R) ? sp[q * 4u + 1u] : 0.0f,
                    (cb + 2u < p.R) ? sp[q * 4u + 2u] : 0.0f, (cb + 3u < p.R) ? sp[q * 4u + 3u] : 0.0f));
            }
        }
    } else {
        ss_dst[0] = half4(0.0h); ss_dst[1] = half4(0.0h);
        ss_dst[2] = half4(0.0h); ss_dst[3] = half4(0.0h);
    }

    threadgroup half4* sf_dst = (threadgroup half4*)(&sF[r_loc][c_blk]);
    threadgroup half4* sg_dst = (threadgroup half4*)(&sG[r_loc][c_blk]);
    if (gn_ld < p.D && c_blk < p.R) {
        const device uchar* fp = forget_w + (ulong(gn_ld) * p.R + c_blk) * 2ul;
        const device uchar* gp = gain_w   + (ulong(gn_ld) * p.R + c_blk) * 2ul;
        if (c_blk + 16u <= p.R) {
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 2u; ++q) {
                const uint4 fu = ink_ld_w4(fp + q * 16u, false, p.align_a);
                const uint4 gu = ink_ld_w4(gp + q * 16u, false, p.align_b);
                sf_dst[q * 2u + 0u] = clamp_f16x4(float4(as_type<float>(fu.x << 16u), as_type<float>(fu.x & 0xFFFF0000u),
                                                         as_type<float>(fu.y << 16u), as_type<float>(fu.y & 0xFFFF0000u)));
                sf_dst[q * 2u + 1u] = clamp_f16x4(float4(as_type<float>(fu.z << 16u), as_type<float>(fu.z & 0xFFFF0000u),
                                                         as_type<float>(fu.w << 16u), as_type<float>(fu.w & 0xFFFF0000u)));
                sg_dst[q * 2u + 0u] = clamp_f16x4(float4(as_type<float>(gu.x << 16u), as_type<float>(gu.x & 0xFFFF0000u),
                                                         as_type<float>(gu.y << 16u), as_type<float>(gu.y & 0xFFFF0000u)));
                sg_dst[q * 2u + 1u] = clamp_f16x4(float4(as_type<float>(gu.z << 16u), as_type<float>(gu.z & 0xFFFF0000u),
                                                         as_type<float>(gu.w << 16u), as_type<float>(gu.w & 0xFFFF0000u)));
            }
        } else {
            const device uchar* f_raw = forget_w + (p.align_a & 3u);
            const device uchar* g_raw = gain_w   + (p.align_b & 3u);
            const ulong base_i = ulong(gn_ld) * p.R + c_blk;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint cb = c_blk + q * 4u;
                sf_dst[q] = clamp_f16x4(float4(
                    (cb + 0u < p.R) ? ink_load_bf16(f_raw, base_i + q * 4u + 0u) : 0.0f,
                    (cb + 1u < p.R) ? ink_load_bf16(f_raw, base_i + q * 4u + 1u) : 0.0f,
                    (cb + 2u < p.R) ? ink_load_bf16(f_raw, base_i + q * 4u + 2u) : 0.0f,
                    (cb + 3u < p.R) ? ink_load_bf16(f_raw, base_i + q * 4u + 3u) : 0.0f));
                sg_dst[q] = clamp_f16x4(float4(
                    (cb + 0u < p.R) ? ink_load_bf16(g_raw, base_i + q * 4u + 0u) : 0.0f,
                    (cb + 1u < p.R) ? ink_load_bf16(g_raw, base_i + q * 4u + 1u) : 0.0f,
                    (cb + 2u < p.R) ? ink_load_bf16(g_raw, base_i + q * 4u + 2u) : 0.0f,
                    (cb + 3u < p.R) ? ink_load_bf16(g_raw, base_i + q * 4u + 3u) : 0.0f));
            }
        }
    } else {
        sf_dst[0] = half4(0.0h); sf_dst[1] = half4(0.0h); sf_dst[2] = half4(0.0h); sf_dst[3] = half4(0.0h);
        sg_dst[0] = half4(0.0h); sg_dst[1] = half4(0.0h); sg_dst[2] = half4(0.0h); sg_dst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 af[2][2], ag[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            af[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint k_end = (p.R + 7u) & ~7u;
    for (uint kk = 0u; kk < k_end; kk += 8u) {
        simdgroup_half8x8 a0, a1, f0, f1, g0, g1;
        simdgroup_load(a0, &sS[sg_m + 0u][kk], 64);
        simdgroup_load(a1, &sS[sg_m + 8u][kk], 64);
        simdgroup_load(f0, &sF[sg_n + 0u][kk], 64, ulong2(0, 0), true);
        simdgroup_load(f1, &sF[sg_n + 8u][kk], 64, ulong2(0, 0), true);
        simdgroup_load(g0, &sG[sg_n + 0u][kk], 64, ulong2(0, 0), true);
        simdgroup_load(g1, &sG[sg_n + 8u][kk], 64, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(af[0][0], a0, f0, af[0][0]);
        simdgroup_multiply_accumulate(af[0][1], a0, f1, af[0][1]);
        simdgroup_multiply_accumulate(af[1][0], a1, f0, af[1][0]);
        simdgroup_multiply_accumulate(af[1][1], a1, f1, af[1][1]);
        simdgroup_multiply_accumulate(ag[0][0], a0, g0, ag[0][0]);
        simdgroup_multiply_accumulate(ag[0][1], a0, g1, ag[0][1]);
        simdgroup_multiply_accumulate(ag[1][0], a1, g0, ag[1][0]);
        simdgroup_multiply_accumulate(ag[1][1], a1, g1, ag[1][1]);
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            const ulong row_base = ulong(gm) * p.D;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const uint gn = n0 + sg_n + j * 8u + fn;
                const float fa0 = af[i][j].thread_elements()[0], fa1 = af[i][j].thread_elements()[1];
                const float ga0 = ag[i][j].thread_elements()[0], ga1 = ag[i][j].thread_elements()[1];
                if (gn + 1u < p.D) {
                    const float2 xv = *(const device float2*)(x   + row_base + gn);
                    const float2 mv = *(const device float2*)(msg + row_base + gn);
                    *(device float2*)(out + row_base + gn) = float2(
                        fma(1.0f - safe_tanh(fa0), xv.x, safe_tanh(ga0) * mv.x),
                        fma(1.0f - safe_tanh(fa1), xv.y, safe_tanh(ga1) * mv.y));
                } else if (gn < p.D) {
                    out[row_base + gn] = fma(1.0f - safe_tanh(fa0), x[row_base + gn], safe_tanh(ga0) * msg[row_base + gn]);
                }
            }
        }
    }
}

// ============================================================================
// Short causal convolutions (static and dynamic, K=4) + optional residual add
//    Static:  w is bf16 [C, 4] chronological (w[c,0]=t-3 .. w[c,3]=t), div = sqrt(5)
//    Dynamic: static_w is bf16 [4, C] lag-order (lag 0=t .. lag 3=t-3),
//             dyn_w is f32 [M, Hkv, 4] (lag 0..3), div = sqrt(9) = 3.0
// ============================================================================

struct SconvParams {
    uint  M;
    uint  C;
    uint  H;         // num heads (for dynamic conv)
    uint  has_add;   // 1 = add residual buffer to conv output
    float inv_div;   // 1/sqrt(5) for static, 1/3 for dynamic
    uint  save_tape; // 1 = write post-step [s0,s1,s2] per t into tape[t, 3, C]
};

kernel void inkling_sconv_unified(
    const device float*  x          [[buffer(0)]],
    const device uchar*  w          [[buffer(1)]], // static [C,4] or dynamic static_w [4,C]
    device float*        conv_state [[buffer(2)]], // [3, C] (0=t-3, 1=t-2, 2=t-1)
    const device float*  add_buf    [[buffer(3), function_constant(FC_INK_STATIC)]],
    device float*        out        [[buffer(4)]],
    constant SconvParams& p         [[buffer(5)]],
    device float*        tape       [[buffer(6)]], // [M, 3, C] when save_tape != 0
    const device float*  dyn_w      [[buffer(7), function_constant(FC_INK_DYN)]], // [M, H, 4]
    uint c                          [[thread_position_in_grid]]
) {
    if (c >= p.C) return;

    float w0, w1, w2, w3;
    uint h = 0u;
    if (FC_INK_DYN) {
        uint head_dim = p.C / p.H;
        h = c / head_dim;
        w0 = ink_load_bf16(w, 0ul * p.C + c); // lag 0 (current)
        w1 = ink_load_bf16(w, 1ul * p.C + c); // lag 1 (s2)
        w2 = ink_load_bf16(w, 2ul * p.C + c); // lag 2 (s1)
        w3 = ink_load_bf16(w, 3ul * p.C + c); // lag 3 (s0)
    } else {
        const ulong wc = (ulong)c * 4u;
        w0 = ink_load_bf16(w, wc + 0u);
        w1 = ink_load_bf16(w, wc + 1u);
        w2 = ink_load_bf16(w, wc + 2u);
        w3 = ink_load_bf16(w, wc + 3u);
    }

    float s0 = conv_state[0u * p.C + c];
    float s1 = conv_state[1u * p.C + c];
    float s2 = conv_state[2u * p.C + c];

    for (uint t = 0; t < p.M; t++) {
        ulong idx = (ulong)t * p.C + c;
        float xv = x[idx];
        float res;
        if (FC_INK_DYN) {
            const device float* dw = dyn_w + ((ulong)t * p.H + h) * 4u;
            float conv = fma(xv, w0 + dw[0],
                         fma(s2, w1 + dw[1],
                         fma(s1, w2 + dw[2],
                             s0 * (w3 + dw[3]))));
            res = (xv + conv) * p.inv_div;
        } else {
            float conv = fma(s0, w0, fma(s1, w1, fma(s2, w2, xv * w3)));
            res = (xv + conv) * p.inv_div;
            if (p.has_add) res += add_buf[idx];
        }
        out[idx] = res;
        s0 = s1;
        s1 = s2;
        s2 = xv;
        if (p.save_tape) {
            ulong tb = (ulong)t * 3u * p.C + c;
            tape[tb + 0u * p.C] = s0;
            tape[tb + 1u * p.C] = s1;
            tape[tb + 2u * p.C] = s2;
        }
    }

    conv_state[0u * p.C + c] = s0;
    conv_state[1u * p.C + c] = s1;
    conv_state[2u * p.C + c] = s2;
}

// Parallel prefill short causal convolution (M >= 16, save_tape == 0).
// Reads conv_state read-only; caller updates conv_state with x[M-3..M-1] after the barrier.
// Grid: (C, ceil_div(M, 8), 1) threads.
kernel void inkling_sconv_prefill(
    const device float*  x          [[buffer(0)]],
    const device uchar*  w          [[buffer(1)]],
    const device float*  conv_state [[buffer(2)]],
    const device float*  add_buf    [[buffer(3), function_constant(FC_INK_STATIC)]],
    device float*        out        [[buffer(4)]],
    constant SconvParams& p         [[buffer(5)]],
    const device float*  dyn_w      [[buffer(6), function_constant(FC_INK_DYN)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t0 = gid.y * 8u;
    if (c >= p.C || t0 >= p.M) return;
    const uint t_end = min(t0 + 8u, p.M);

    float w0, w1, w2, w3;
    uint h = 0u;
    if (FC_INK_DYN) {
        const uint head_dim = p.C / p.H;
        h = c / head_dim;
        w0 = ink_load_bf16(w, 0ul * p.C + c);
        w1 = ink_load_bf16(w, 1ul * p.C + c);
        w2 = ink_load_bf16(w, 2ul * p.C + c);
        w3 = ink_load_bf16(w, 3ul * p.C + c);
    } else {
        const ulong wc = ulong(c) * 4ul;
        w0 = ink_load_bf16(w, wc + 0u);
        w1 = ink_load_bf16(w, wc + 1u);
        w2 = ink_load_bf16(w, wc + 2u);
        w3 = ink_load_bf16(w, wc + 3u);
    }

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = conv_state[0u * p.C + c];
        s1 = conv_state[1u * p.C + c];
        s2 = conv_state[2u * p.C + c];
    } else {
        s0 = (t0 >= 3u) ? x[ulong(t0 - 3u) * p.C + c] : conv_state[(t0) * p.C + c];
        s1 = (t0 >= 2u) ? x[ulong(t0 - 2u) * p.C + c] : conv_state[(t0 + 1u) * p.C + c];
        s2 = x[ulong(t0 - 1u) * p.C + c];
    }

    for (uint t = t0; t < t_end; ++t) {
        const ulong idx = ulong(t) * p.C + c;
        const float xv = x[idx];
        float res;
        if (FC_INK_DYN) {
            const device float* dw = dyn_w + (ulong(t) * p.H + h) * 4ul;
            const float conv = fma(xv, w0 + dw[0],
                               fma(s2, w1 + dw[1],
                               fma(s1, w2 + dw[2],
                                   s0 * (w3 + dw[3]))));
            res = (xv + conv) * p.inv_div;
        } else {
            const float conv = fma(s0, w0, fma(s1, w1, fma(s2, w2, xv * w3)));
            res = (xv + conv) * p.inv_div;
            if (p.has_add) res += add_buf[idx];
        }
        out[idx] = res;
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

// ============================================================================
// Head prep (L2 clip, value norm, log scale, KV cache write)
// ============================================================================

struct InkAttnParams {
    uint  M;
    uint  Hq;           // 24
    uint  Hkv;          // 8
    uint  D;            // 128
    uint  d_rel;        // 16
    uint  rel_extent;   // 1024
    uint  window;       // 1024 for sliding, 0 for global
    uint  pos;          // start pos of current batch
    uint  kv_len;       // total logical tokens seen after append (pos + M)
    uint  kv_cap;       // allocated capacity (>= window + chunk_size for sliding ring, max_seq for global)
    float qk_clip;      // 22.627417
    float rel_clip;     // 8.0
    float log_alpha;    // 0.1
    float log_floor;    // 8192.0
    float eps;          // 1e-6
    float scale;        // 1/sqrt(128)
    uint  num_splits;
};

kernel void inkling_q_rel_prep(
    const device float*  q_in      [[buffer(0)]],
    const device uchar*  q_scale   [[buffer(1)]], // bf16 [Hq, D]
    const device float*  r_in      [[buffer(2)]],
    const device uchar*  r_scale   [[buffer(3)]], // bf16 [Hq, d_rel]
    device float*        q_out     [[buffer(4)]],
    device float*        r_out     [[buffer(5)]],
    constant InkAttnParams& p      [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    float tau = 1.0f;
    if (p.window == 0u) {
        float ratio = max(float(p.pos + t + 1u) / p.log_floor, 1.0f);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    // Q: D = 128, 4 elements per lane
    ulong q_off = ((ulong)t * p.Hq + h) * p.D;
    const device float* qp = q_in + q_off;
    const ulong qs_base = (ulong)h * p.D;
    device float* qdst = q_out + q_off;

    float q0 = qp[lane]        * ink_load_bf16(q_scale, qs_base + lane);
    float q1 = qp[lane + 32u]  * ink_load_bf16(q_scale, qs_base + lane + 32u);
    float q2 = qp[lane + 64u]  * ink_load_bf16(q_scale, qs_base + lane + 64u);
    float q3 = qp[lane + 96u]  * ink_load_bf16(q_scale, qs_base + lane + 96u);
    float qsq = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
    float qmul = min(1.0f, p.qk_clip / (sqrt(qsq) + 1e-6f)) * tau;

    qdst[lane]        = q0 * qmul;
    qdst[lane + 32u]  = q1 * qmul;
    qdst[lane + 64u]  = q2 * qmul;
    qdst[lane + 96u]  = q3 * qmul;

    // Rel: d_rel = 16, lanes 0..15
    ulong r_off = ((ulong)t * p.Hq + h) * p.d_rel;
    float rv = (lane < p.d_rel)
        ? (r_in[r_off + lane] * ink_load_bf16(r_scale, (ulong)h * p.d_rel + lane))
        : 0.0f;
    float rsq = simd_sum(rv * rv);
    if (lane < p.d_rel) {
        float rmul = min(1.0f, p.rel_clip / (sqrt(rsq) + 1e-6f)) * tau;
        r_out[r_off + lane] = rv * rmul;
    }
}

kernel void inkling_kv_prep_write(
    const device float* k_in    [[buffer(0)]],
    const device float* v_in    [[buffer(1)]],
    device half*        k_cache [[buffer(2)]], // [kv_cap, Hkv, D]
    device half*        v_cache [[buffer(3)]], // [kv_cap, Hkv, D]
    constant InkAttnParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;

    ulong src_off = ((ulong)t * p.Hkv + h) * p.D;
    const device float* kp = k_in + src_off;
    const device float* vp = v_in + src_off;

    uint seq_pos = p.pos + t;
    uint slot = (p.window > 0u) ? (seq_pos % p.kv_cap) : seq_pos;
    ulong dst_off = ((ulong)slot * p.Hkv + h) * p.D;
    device half* kdst = k_cache + dst_off;
    device half* vdst = v_cache + dst_off;

    // K: L2 clip (no learned scale)
    float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
    float ksq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
    float kmul = min(1.0f, p.qk_clip / (sqrt(ksq) + 1e-6f));
    kdst[lane]        = half(k0 * kmul);
    kdst[lane + 32u]  = half(k1 * kmul);
    kdst[lane + 64u]  = half(k2 * kmul);
    kdst[lane + 96u]  = half(k3 * kmul);

    // V: RMSNorm without a weight (use_value_norm_no_gamma = true)
    float v0 = vp[lane], v1 = vp[lane + 32u], v2 = vp[lane + 64u], v3 = vp[lane + 96u];
    float vsq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
    float vmul = rsqrt(vsq / float(p.D) + p.eps);
    vdst[lane]        = half(v0 * vmul);
    vdst[lane + 32u]  = half(v1 * vmul);
    vdst[lane + 64u]  = half(v2 * vmul);
    vdst[lane + 96u]  = half(v3 * vmul);
}

// ============================================================================
// Relative position bias profiles:
//    profiles[t, h, d] = sum_{r=0..15} rel[t, h, r] * rel_basis[r, d]
// ============================================================================

kernel void inkling_rel_profiles(
    const device float*  rel       [[buffer(0)]], // [M, Hq, 16]
    const device uchar*  rel_basis [[buffer(1)]], // bf16 [16, 1024]
    device float*        profiles  [[buffer(2)]], // [M, Hq, 1024]
    constant InkAttnParams& p      [[buffer(3)]],
    uint3 gid                      [[thread_position_in_grid]]
) {
    uint d = gid.x; // 0..rel_extent-1
    uint h = gid.y; // 0..Hq-1
    uint t = gid.z; // 0..M-1
    if (d >= p.rel_extent || h >= p.Hq || t >= p.M) return;

    const device float* rp = rel + ((ulong)t * p.Hq + h) * p.d_rel;
    float acc = 0.0f;
    for (uint r = 0; r < p.d_rel; r++) {
        acc = fma(rp[r], ink_load_bf16(rel_basis, (ulong)r * p.rel_extent + d), acc);
    }
    profiles[((ulong)t * p.Hq + h) * p.rel_extent + d] = acc;
}

// Fast small-M (M <= 4) relative bias profile kernel: caches rel[t, 0..Hq-1, 0..15] in TG memory
// and loads rel_basis[0..15, d] once per distance across all Hq heads (24x fewer rel_basis loads).
// Grid: (ceil_div(active_dist, 64), M, 1), TG: (64, 1, 1)
kernel void inkling_rel_profiles_m1(
    const device float*  rel       [[buffer(0)]], // [M, Hq, 16]
    const device uchar*  rel_basis [[buffer(1)]], // bf16 [16, rel_extent]
    device float*        profiles  [[buffer(2)]], // [M, Hq, rel_extent]
    constant InkAttnParams& p      [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]]
) {
    const uint t = tgid.y;
    const uint d = tgid.x * 64u + tid;
    const uint active_dist = min(p.rel_extent, p.kv_len);
    if (t >= p.M) return;

    // Cache rel[t, 0..Hq-1, 0..15] in TG memory (Hq <= 32 -> <= 2 KiB).
    threadgroup float sR[32][16];
    const uint total_r = p.Hq * 16u;
    const device float* rt = rel + ulong(t) * total_r;
    for (uint idx = tid; idx < total_r; idx += 64u) {
        sR[idx >> 4u][idx & 15u] = rt[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= active_dist) return;
    float b[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
        b[r] = ink_load_bf16(rel_basis, ulong(r) * p.rel_extent + d);
    }
    device float* pbase = profiles + ulong(t) * p.Hq * p.rel_extent + d;
    for (uint h = 0u; h < p.Hq; ++h) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) {
            acc = fma(sR[h][r], b[r], acc);
        }
        pbase[ulong(h) * p.rel_extent] = acc;
    }
}

// Tiled MMA relative bias profiles for prefill (M >= 4): [M*Hq, 16] @ [16, active_dist].
// BM=32, BN=64, BK=16, 4 simdgroups (128 threads), 3,456 B TG memory.
// Grid: (ceil_div(active_dist, 64), ceil_div(M * Hq, 32), 1), TG: (128, 1, 1)
kernel void inkling_rel_profiles_tiled(
    const device float*  rel       [[buffer(0)]], // [M*Hq, 16]
    const device uchar*  rel_basis [[buffer(1)]], // bf16 [16, rel_extent]
    device float*        profiles  [[buffer(2)]], // [M*Hq, rel_extent]
    constant InkAttnParams& p      [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint total_rows  = p.M * p.Hq;
    const uint active_dist = min(p.rel_extent, p.kv_len);
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= total_rows || n0 >= active_dist) return;

    alignas(16) threadgroup half sA[32][20];
    alignas(16) threadgroup half sB[16][68];

    // Load sA[32][16]: 128 threads x 4 floats (1 float4) = 512 elems.
    const uint ar = tid >> 2u;       // 0..31
    const uint ac = (tid & 3u) * 4u; // 0, 4, 8, 12
    const uint gm_a = m0 + ar;
    if (gm_a < total_rows) {
        const float4 xv = *(const device float4*)(rel + ulong(gm_a) * 16ul + ac);
        *(threadgroup half4*)(&sA[ar][ac]) = clamp_f16x4(xv);
    } else {
        *(threadgroup half4*)(&sA[ar][ac]) = half4(0.0h);
    }

    // Load sB[16][64]: 128 threads x 8 bf16s = 1024 elems.
    const uint br = tid >> 3u;       // 0..15
    const uint bc = (tid & 7u) * 8u; // 0, 8, ..., 56
    const ulong bbase = ulong(br) * p.rel_extent + n0 + bc;
    half4 bv0 = half4(0.0h), bv1 = half4(0.0h);
    if (n0 + bc + 8u <= active_dist) {
        // Safe byte-offset loads via packed_uchar4 for arbitrary alignment
        const device uchar* bp = rel_basis + bbase * 2ul;
        const uint p0 = tfc_ld_u32_b(bp +  0u);
        const uint p1 = tfc_ld_u32_b(bp +  4u);
        const uint p2 = tfc_ld_u32_b(bp +  8u);
        const uint p3 = tfc_ld_u32_b(bp + 12u);
        bv0 = clamp_f16x4(float4(as_type<float>(p0 << 16u), as_type<float>(p0 & 0xFFFF0000u),
                                 as_type<float>(p1 << 16u), as_type<float>(p1 & 0xFFFF0000u)));
        bv1 = clamp_f16x4(float4(as_type<float>(p2 << 16u), as_type<float>(p2 & 0xFFFF0000u),
                                 as_type<float>(p3 << 16u), as_type<float>(p3 & 0xFFFF0000u)));
    } else {
        float tmp[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            tmp[i] = (n0 + bc + i < active_dist) ? ink_load_bf16(rel_basis, bbase + i) : 0.0f;
        }
        bv0 = clamp_f16x4(float4(tmp[0], tmp[1], tmp[2], tmp[3]));
        bv1 = clamp_f16x4(float4(tmp[4], tmp[5], tmp[6], tmp[7]));
    }
    *(threadgroup half4*)(&sB[br][bc + 0u]) = bv0;
    *(threadgroup half4*)(&sB[br][bc + 4u]) = bv1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 16u; kk += 8u) {
        simdgroup_half8x8 a0, a1, bm[4];
        simdgroup_load(a0, &sA[sg_m + 0u][kk], 20);
        simdgroup_load(a1, &sA[sg_m + 8u][kk], 20);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_load(bm[j], &sB[kk][sg_n + j * 8u], 68);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_multiply_accumulate(acc[0][j], a0, bm[j], acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, bm[j], acc[1][j]);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < total_rows) {
            device float* dst = profiles + ulong(gm) * p.rel_extent;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint gn = n0 + sg_n + j * 8u + fn;
                if (gn + 1u < active_dist) {
                    *(device float2*)(dst + gn) = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                } else if (gn < active_dist) {
                    dst[gn] = acc[i][j].thread_elements()[0];
                }
            }
        }
    }
}

// ============================================================================
// Online-softmax GQA attention with relative bias, per-token sink and sigmoid output gate
//    One simdgroup (32 threads) per (h, t). D = 128, so each lane holds 4 floats.
//    The sink acts as a key with value 0: the softmax starts at m_max = sink[t, h], l_sum = 1, acc = 0.
// ============================================================================

kernel void inkling_rel_sink_attn_gated(
    const device float* q_in     [[buffer(0)]],
    const device float* profiles [[buffer(1)]], // [M, Hq, rel_extent]
    const device float* sink_in  [[buffer(2)]], // [M, Hq]
    const device float* gate_in  [[buffer(3)]], // [M, Hq, D]
    const device half*  k_cache  [[buffer(4)]], // [kv_cap, Hkv, D]
    const device half*  v_cache  [[buffer(5)]], // [kv_cap, Hkv, D]
    device float*       out      [[buffer(6)]], // [M, Hq, D]
    constant InkAttnParams& p    [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    uint hkv = h / (p.Hq / p.Hkv);
    ulong q_off = ((ulong)t * p.Hq + h) * p.D;
    const device float* qp = q_in + q_off;
    const device float* gp = gate_in + q_off;
    const device float* prof = profiles + ((ulong)t * p.Hq + h) * p.rel_extent;
    device float* op = out + q_off;

    float q0 = qp[lane], q1 = qp[lane + 32u], q2 = qp[lane + 64u], q3 = qp[lane + 96u];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // Start the online softmax from the query-dependent attention sink, whose value is 0.
    float m_max = sink_in[(ulong)t * p.Hq + h];
    float l_sum = 1.0f;

    uint q_pos = p.pos + t;
    uint k_start = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint k_end   = q_pos + 1u;

    ulong kv_stride = (ulong)p.Hkv * p.D;
    ulong head_off  = (ulong)hkv * p.D;

    for (uint kpos = k_start; kpos < k_end; kpos++) {
        uint slot = (p.window > 0u) ? (kpos % p.kv_cap) : kpos;
        const device half* kp = k_cache + (ulong)slot * kv_stride + head_off;
        float dot = fma(q0, float(kp[lane]),
                    fma(q1, float(kp[lane + 32u]),
                    fma(q2, float(kp[lane + 64u]),
                        q3 * float(kp[lane + 96u]))));
        uint dist = q_pos - kpos;
        float bias = (dist < p.rel_extent) ? prof[dist] : 0.0f;
        float score = fma(simd_sum(dot), p.scale, bias);

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta  = exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;

        const device half* vp = v_cache + (ulong)slot * kv_stride + head_off;
        a0 = fma(a0, alpha, beta * float(vp[lane]));
        a1 = fma(a1, alpha, beta * float(vp[lane + 32u]));
        a2 = fma(a2, alpha, beta * float(vp[lane + 64u]));
        a3 = fma(a3, alpha, beta * float(vp[lane + 96u]));
    }

    float inv_l = 1.0f / l_sum;
    op[lane]        = (a0 * inv_l) * sigmoid_f32(gp[lane]);
    op[lane + 32u]  = (a1 * inv_l) * sigmoid_f32(gp[lane + 32u]);
    op[lane + 64u]  = (a2 * inv_l) * sigmoid_f32(gp[lane + 64u]);
    op[lane + 96u]  = (a3 * inv_l) * sigmoid_f32(gp[lane + 96u]);
}

// ============================================================================
// High-occupancy Split-K GQA FlashDecoding for Inkling-2 (D = 128)
//   - 4 simdgroups (128 threads) per (hkv, t, split_idx).
//   - Shares each K/V half4 load across all GQA query heads (3x DRAM reduction).
//   - Zero integer modulo in inner loop; exp2 SFU; FP32 partial outputs.
//   - When num_splits == 1: folds sink + sigmoid gate directly into out.
//   - When num_splits > 1: writes Part_O / Part_LSE (without sink); combine folds sink once.
// Grid: (Hkv, M, num_splits), TG: (128, 1, 1)
// ============================================================================

constant float kInkLog2E = 1.4426950408889634f;

template <uint GQA>
inline void ink_attn_splitk_body(
    const device float* q_in,
    const device float* profiles,
    const device float* sink_in,
    const device float* gate_in,
    const device half*  k_cache,
    const device half*  v_cache,
    device float*       out_or_part,
    device float*       part_lse,
    constant InkAttnParams& p,
    uint hkv, uint t, uint split_idx, uint sg, uint lane,
    threadgroup float*  s_m,    // [GQA * 4]
    threadgroup float*  s_l,    // [GQA * 4]
    threadgroup float4* s_a     // [GQA * 4 * 32]
) {
    const uint d4 = lane * 4u;
    const float q_scale = p.scale * kInkLog2E;

    float4 q[GQA];
    const device float* prof_ptr[GQA];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < GQA; ++g) {
        const uint h = hkv * GQA + g;
        const ulong q_off = (ulong(t) * p.Hq + h) * 128ul + d4;
        q[g] = (*(const device float4*)(q_in + q_off)) * q_scale;
        prof_ptr[g] = profiles + (ulong(t) * p.Hq + h) * p.rel_extent;
    }

    const uint q_pos   = p.pos + t;
    const uint k_start = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    const uint k_end   = q_pos + 1u;
    const uint total_k = k_end - k_start;

    const uint per_s = (total_k + p.num_splits - 1u) / p.num_splits;
    const uint s_lo  = k_start + min(total_k, split_idx * per_s);
    const uint s_hi  = min(k_end, s_lo + per_s);

    const ulong kv_stride = ulong(p.Hkv) * 128ul;
    const ulong head_off  = ulong(hkv) * 128ul;

    float m_max[GQA];
    float l_sum[GQA];
    float4 acc[GQA];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < GQA; ++g) {
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
        acc[g]   = float4(0.0f);
    }

    uint kpos = s_lo + sg;
    uint slot = (p.window > 0u && kpos < s_hi) ? (kpos % p.kv_cap) : kpos;
    for (; kpos < s_hi; kpos += 4u) {
        const ulong kv_off = ulong(slot) * kv_stride + head_off + d4;
        const float4 kf = float4(*(const device half4*)(k_cache + kv_off));
        const float4 vf = float4(*(const device half4*)(v_cache + kv_off));
        const uint dist = q_pos - kpos;
        const bool has_rel = (dist < p.rel_extent);

        #pragma clang loop unroll(full)
        for (uint g = 0u; g < GQA; ++g) {
            float sc = simd_sum(dot(q[g], kf));
            if (has_rel) sc = fma(prof_ptr[g][dist], kInkLog2E, sc);
            const float m_new = max(m_max[g], sc);
            const float alpha = (m_max[g] > -INFINITY) ? exp2(m_max[g] - m_new) : 0.0f;
            const float beta  = exp2(sc - m_new);
            l_sum[g] = fma(l_sum[g], alpha, beta);
            m_max[g] = m_new;
            acc[g]   = fma(acc[g], float4(alpha), float4(beta) * vf);
        }

        if (p.window > 0u) {
            if (p.kv_cap >= 4u) {
                slot += 4u;
                if (slot >= p.kv_cap) slot -= p.kv_cap;
            } else {
                slot = (kpos + 4u) % p.kv_cap;
            }
        } else {
            slot += 4u;
        }
    }

    // Store each simdgroup's partial state to TG memory.
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < GQA; ++g) {
        if (lane == 0u) {
            s_m[g * 4u + sg] = m_max[g];
            s_l[g * 4u + sg] = l_sum[g];
        }
        s_a[(g * 4u + sg) * 32u + lane] = acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroups 0..GQA-1 each finalize one head in parallel.
    if (sg < GQA) {
        const uint g = sg;
        const uint h = hkv * GQA + g;
        float m0 = s_m[g * 4u + 0u], m1 = s_m[g * 4u + 1u];
        float m2 = s_m[g * 4u + 2u], m3 = s_m[g * 4u + 3u];
        float m_g = max(max(m0, m1), max(m2, m3));

        if (p.num_splits == 1u) {
            const float sink_l2 = sink_in[ulong(t) * p.Hq + h] * kInkLog2E;
            m_g = max(m_g, sink_l2);
            float l_tot = exp2(sink_l2 - m_g);
            float4 a_tot = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const float ms = s_m[g * 4u + s];
                if (ms > -INFINITY) {
                    const float w = exp2(ms - m_g);
                    l_tot = fma(w, s_l[g * 4u + s], l_tot);
                    a_tot = fma(float4(w), s_a[(g * 4u + s) * 32u + lane], a_tot);
                }
            }
            const ulong q_off = (ulong(t) * p.Hq + h) * 128ul + d4;
            const float4 gv = *(const device float4*)(gate_in + q_off);
            const float inv_l = 1.0f / l_tot;
            const float4 sig = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
            *(device float4*)(out_or_part + q_off) = (a_tot * inv_l) * sig;
        } else {
            const ulong slot_id = (ulong(t) * p.Hq + h) * p.num_splits + split_idx;
            if (m_g > -INFINITY) {
                float l_tot = 0.0f;
                float4 a_tot = float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = s_m[g * 4u + s];
                    if (ms > -INFINITY) {
                        const float w = exp2(ms - m_g);
                        l_tot = fma(w, s_l[g * 4u + s], l_tot);
                        a_tot = fma(float4(w), s_a[(g * 4u + s) * 32u + lane], a_tot);
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                *(device float4*)(out_or_part + slot_id * 128ul + d4) = a_tot * inv_l;
                if (lane == 0u) part_lse[slot_id] = (l_tot > 0.0f) ? (m_g + log2(l_tot)) : -INFINITY;
            } else {
                if (lane == 0u) part_lse[slot_id] = -INFINITY;
            }
        }
    }
}

kernel void inkling_rel_sink_attn_splitk(
    const device float* q_in        [[buffer(0)]],
    const device float* profiles    [[buffer(1)]],
    const device float* sink_in     [[buffer(2)]],
    const device float* gate_in     [[buffer(3)]],
    const device half*  k_cache     [[buffer(4)]],
    const device half*  v_cache     [[buffer(5)]],
    device float*       out_or_part [[buffer(6)]],
    device float*       part_lse    [[buffer(7)]],
    constant InkAttnParams& p       [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint hkv       = tgid.x;
    const uint t         = tgid.y;
    const uint split_idx = tgid.z;
    if (hkv >= p.Hkv || t >= p.M || split_idx >= p.num_splits) return;

    threadgroup float  s_m[16];
    threadgroup float  s_l[16];
    threadgroup float4 s_a[512]; // 4 heads * 4 SGs * 32 lanes = 8,192 B

    const uint gqa = p.Hq / p.Hkv;
    if (gqa == 3u) {
        ink_attn_splitk_body<3u>(q_in, profiles, sink_in, gate_in, k_cache, v_cache,
                                 out_or_part, part_lse, p, hkv, t, split_idx, sg, lane, s_m, s_l, s_a);
    } else if (gqa == 2u) {
        ink_attn_splitk_body<2u>(q_in, profiles, sink_in, gate_in, k_cache, v_cache,
                                 out_or_part, part_lse, p, hkv, t, split_idx, sg, lane, s_m, s_l, s_a);
    } else if (gqa == 1u) {
        ink_attn_splitk_body<1u>(q_in, profiles, sink_in, gate_in, k_cache, v_cache,
                                 out_or_part, part_lse, p, hkv, t, split_idx, sg, lane, s_m, s_l, s_a);
    } else if (gqa == 4u) {
        ink_attn_splitk_body<4u>(q_in, profiles, sink_in, gate_in, k_cache, v_cache,
                                 out_or_part, part_lse, p, hkv, t, split_idx, sg, lane, s_m, s_l, s_a);
    }
}

// Pass 2 combine for Split-K attention (used by both splitk decode and splitk flash_attn).
// Folds query-dependent sink once and applies sigmoid output gate.
// Grid: (Hq, M, 1), TG: (32, 1, 1)
kernel void inkling_rel_sink_attn_combine(
    const device float* part_o   [[buffer(0)]], // [M, Hq, num_splits, 128]
    const device float* part_lse [[buffer(1)]], // [M, Hq, num_splits]
    const device float* sink_in  [[buffer(2)]], // [M, Hq]
    const device float* gate_in  [[buffer(3)]], // [M, Hq, 128]
    device float*       out      [[buffer(4)]], // [M, Hq, 128]
    constant InkAttnParams& p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    const uint d4 = lane * 4u;
    const ulong slot_base = (ulong(t) * p.Hq + h) * p.num_splits;
    float m_max = sink_in[ulong(t) * p.Hq + h] * kInkLog2E;
    float l_sum = 1.0f;
    float4 acc  = float4(0.0f);

    for (uint s = 0u; s < p.num_splits; ++s) {
        const float lse = part_lse[slot_base + s];
        if (lse > -INFINITY) {
            const float m_new = max(m_max, lse);
            const float alpha = exp2(m_max - m_new);
            const float beta  = exp2(lse - m_new);
            const float4 po   = *(const device float4*)(part_o + (slot_base + s) * 128ul + d4);
            acc   = fma(acc, float4(alpha), float4(beta) * po);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
        }
    }

    const ulong out_off = (ulong(t) * p.Hq + h) * 128ul + d4;
    const float4 gv = *(const device float4*)(gate_in + out_off);
    const float inv_l = 1.0f / l_sum;
    const float4 sig = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
    *(device float4*)(out + out_off) = (acc * inv_l) * sig;
}

// ============================================================================
// FlashAttention MMA with relative bias, sink, sliding window & Split-K (D = 128)
//   BQ = 32 Q-rows (GQA-packed per KV head), BK = 32 K-tokens, 4 simdgroups (128 threads).
//   11,008 B TG memory (sKV[32][136] + sP[32][36]); zero sRed/sAlpha/sOut.
//   Grid: (ceil_div(M * gqa, 32), Hkv, num_splits), TG: (128, 1, 1)
// ============================================================================

kernel void inkling_rel_sink_flash_attn(
    const device float* q_in        [[buffer(0)]],
    const device float* profiles    [[buffer(1)]],
    const device float* sink_in     [[buffer(2)]],
    const device float* gate_in     [[buffer(3)]],
    const device half*  k_cache     [[buffer(4)]],
    const device half*  v_cache     [[buffer(5)]],
    device float*       out_or_part [[buffer(6)]],
    device float*       part_lse    [[buffer(7)]],
    constant InkAttnParams& p       [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u, BK = 32u, KV_STRIDE = 136u, P_STRIDE = 36u;
    const uint gqa          = p.Hq / p.Hkv;
    const uint q_tile       = tgid.x;
    const uint hkv          = tgid.y;
    const uint split_idx    = tgid.z;
    const uint total_q_rows = p.M * gqa;
    const uint q_row_base   = q_tile * BQ;
    if (hkv >= p.Hkv || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    alignas(16) threadgroup half sKV[BK][KV_STRIDE]; // 8,704 B (reused for Q init, K, V)
    alignas(16) threadgroup half sP[BQ][P_STRIDE];   // 2,304 B

    // 1. Load Q[32, 128] scaled by scale * LOG2E into sKV, then into Q_reg[16] per simdgroup.
    {
        const uint qr_ld = tid >> 2u;       // 0..31
        const uint qc_ld = (tid & 3u) * 32u; // 0, 32, 64, 96
        const uint q_row = q_row_base + qr_ld;
        const float4 v_sc = float4(p.scale * kInkLog2E);
        threadgroup half4* dst = (threadgroup half4*)(&sKV[qr_ld][qc_ld]);
        if (q_row < total_q_rows) {
            const uint qt = q_row / gqa;
            const uint qh = hkv * gqa + (q_row % gqa);
            const device float4* qp = (const device float4*)(q_in + (ulong(qt) * p.Hq + qh) * 128ul + qc_ld);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) dst[i] = clamp_f16x4(qp[i] * v_sc);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  Q_reg[16];
    simdgroup_float8x8 O_acc[16];
    #pragma clang loop unroll(full)
    for (uint di = 0u; di < 16u; ++di) {
        simdgroup_load(Q_reg[di], &sKV[sg * 8u][di * 8u], KV_STRIDE);
        O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint sg_row_base = q_row_base + sg * 8u;
    const bool sg_active   = (sg_row_base < total_q_rows);
    const uint my_q_row    = sg_row_base + fm;
    const bool my_valid    = (my_q_row < total_q_rows);
    const uint my_qt       = my_valid ? (my_q_row / gqa) : 0u;
    const uint my_qh       = my_valid ? (hkv * gqa + (my_q_row % gqa)) : 0u;
    const uint my_q_pos    = p.pos + my_qt;
    const uint my_k_min    = (p.window > 0u && my_q_pos + 1u > p.window) ? (my_q_pos + 1u - p.window) : 0u;
    const device float* my_prof = my_valid ? (profiles + (ulong(my_qt) * p.Hq + my_qh) * p.rel_extent) : profiles;

    float row_max = (p.num_splits == 1u && my_valid) ? (sink_in[ulong(my_qt) * p.Hq + my_qh] * kInkLog2E) : -INFINITY;
    float row_sum = (p.num_splits == 1u && my_valid) ? 1.0f : 0.0f;

    const uint q_row_end  = min(total_q_rows, q_row_base + BQ);
    const uint qt_min     = q_row_base / gqa;
    const uint qt_max     = (q_row_end - 1u) / gqa;
    const uint q_pos_min  = p.pos + qt_min;
    const uint q_pos_max  = p.pos + qt_max;
    const uint win_lo_min = (p.window > 0u && q_pos_min + 1u > p.window) ? (q_pos_min + 1u - p.window) : 0u;
    const uint win_lo_max = (p.window > 0u && q_pos_max + 1u > p.window) ? (q_pos_max + 1u - p.window) : 0u;
    const uint eff_k_end  = min(p.kv_len, q_pos_max + 1u);

    const uint tile_lo      = win_lo_min / BK;
    const uint tile_hi      = (eff_k_end + BK - 1u) / BK;
    const uint active_tiles = (tile_hi > tile_lo) ? (tile_hi - tile_lo) : 0u;
    const uint q_div        = active_tiles / p.num_splits;
    const uint r_rem        = active_tiles % p.num_splits;
    const uint vt_start     = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint vt_end       = vt_start + q_div + (split_idx < r_rem ? 1u : 0u);

    const ulong kv_stride = ulong(p.Hkv) * 128ul;
    const ulong head_off  = ulong(hkv) * 128ul;

    for (uint vt = vt_start; vt < vt_end; ++vt) {
        if (vt > vt_start) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_base       = vt * BK;
        const uint tile_valid_k = (k_base < eff_k_end) ? min(BK, eff_k_end - k_base) : 0u;

        // 2a. Load K[32, 128] into sKV with coalesced 128-bit uint4 loads.
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint tk  = it * 8u + (tid >> 4u);
            const uint vec = tid & 15u;
            uint4 raw = uint4(0u);
            if (tk < tile_valid_k) {
                const uint kpos = k_base + tk;
                const uint slot = (p.window > 0u) ? (kpos % p.kv_cap) : kpos;
                raw = *(const device uint4*)(k_cache + ulong(slot) * kv_stride + head_off + vec * 8u);
            }
            *(threadgroup uint4*)(&sKV[tk][vec * 8u]) = raw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. S[8, 32] = Q_reg[8, 128] @ sKV[32, 128]^T
        simdgroup_float8x8 S[4];
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 4u; ++ki) S[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 16u; ++di) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < 4u; ++ki) {
                    simdgroup_half8x8 K_frag;
                    simdgroup_load(K_frag, &sKV[ki * 8u][di * 8u], KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[ki], Q_reg[di], K_frag, S[ki]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Load V[32, 128] into sKV AND compute online softmax + relative bias into sP concurrently!
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint tk  = it * 8u + (tid >> 4u);
            const uint vec = tid & 15u;
            uint4 raw = uint4(0u);
            if (tk < tile_valid_k) {
                const uint kpos = k_base + tk;
                const uint slot = (p.window > 0u) ? (kpos % p.kv_cap) : kpos;
                raw = *(const device uint4*)(v_cache + ulong(slot) * kv_stride + head_off + vec * 8u);
            }
            *(threadgroup uint4*)(&sKV[tk][vec * 8u]) = raw;
        }

        if (sg_active) {
            const bool no_rel_tile   = (q_pos_min >= k_base + 31u + p.rel_extent);
            const bool interior_tile = (tile_valid_k == BK) && (k_base + 31u <= q_pos_min) &&
                                       (p.window == 0u || k_base >= win_lo_max);

            float sc0[4], sc1[4];
            float rmax = -INFINITY;
            if (interior_tile) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < 4u; ++ki) {
                    float v0 = S[ki].thread_elements()[0];
                    float v1 = S[ki].thread_elements()[1];
                    if (!no_rel_tile && my_valid) {
                        const uint kpos0 = k_base + ki * 8u + fn;
                        const uint d0    = my_q_pos - kpos0;
                        if (d0 < p.rel_extent) v0 = fma(my_prof[d0], kInkLog2E, v0);
                        if (d0 - 1u < p.rel_extent) v1 = fma(my_prof[d0 - 1u], kInkLog2E, v1);
                    }
                    sc0[ki] = my_valid ? v0 : -INFINITY;
                    sc1[ki] = my_valid ? v1 : -INFINITY;
                    rmax = max(rmax, max(sc0[ki], sc1[ki]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < 4u; ++ki) {
                    const uint c0    = ki * 8u + fn;
                    const uint c1    = c0 + 1u;
                    const uint kpos0 = k_base + c0;
                    const uint kpos1 = k_base + c1;
                    const bool ok0   = my_valid && (c0 < tile_valid_k) && (kpos0 <= my_q_pos) && (kpos0 >= my_k_min);
                    const bool ok1   = my_valid && (c1 < tile_valid_k) && (kpos1 <= my_q_pos) && (kpos1 >= my_k_min);
                    float v0 = -INFINITY, v1 = -INFINITY;
                    if (ok0) {
                        v0 = S[ki].thread_elements()[0];
                        if (!no_rel_tile) {
                            const uint d0 = my_q_pos - kpos0;
                            if (d0 < p.rel_extent) v0 = fma(my_prof[d0], kInkLog2E, v0);
                        }
                    }
                    if (ok1) {
                        v1 = S[ki].thread_elements()[1];
                        if (!no_rel_tile) {
                            const uint d1 = my_q_pos - kpos1;
                            if (d1 < p.rel_extent) v1 = fma(my_prof[d1], kInkLog2E, v1);
                        }
                    }
                    sc0[ki] = v0;
                    sc1[ki] = v1;
                    rmax = max(rmax, max(v0, v1));
                }
            }

            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8u));

            float alpha = 1.0f;
            if (rmax > -INFINITY) {
                const float m_prev = row_max;
                const float m_new  = max(m_prev, rmax);
                alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                float tile_l = 0.0f;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < 4u; ++ki) {
                    const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                    const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                    tile_l += p0 + p1;
                    *(threadgroup half2*)(&sP[sg * 8u + fm][ki * 8u + fn]) = half2(half(p0), half(p1));
                }
                tile_l += simd_shuffle_xor(tile_l, 1u);
                tile_l += simd_shuffle_xor(tile_l, 8u);
                row_sum = fma(row_sum, alpha, tile_l);
                row_max = m_new;
            } else {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < 4u; ++ki) {
                    *(threadgroup half2*)(&sP[sg * 8u + fm][ki * 8u + fn]) = half2(0.0h);
                }
            }

            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 16u; ++di) {
                    O_acc[di].thread_elements()[0] = (alpha == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[0] * alpha);
                    O_acc[di].thread_elements()[1] = (alpha == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[1] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. O_acc[8, 128] += P[8, 32] @ V[32, 128]
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < 4u; ++ki) {
                simdgroup_half8x8 P_frag;
                simdgroup_load(P_frag, &sP[sg * 8u][ki * 8u], P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_half8x8 V_frag;
                    simdgroup_load(V_frag, &sKV[ki * 8u][di * 8u], KV_STRIDE);
                    simdgroup_multiply_accumulate(O_acc[di], P_frag, V_frag, O_acc[di]);
                }
            }
        }
    }

    // 3. Epilogue: direct register writeback with zero extra TG memory or barriers.
    if (my_valid) {
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        const float inv_l  = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits == 1u) {
            const ulong out_off = (ulong(my_qt) * p.Hq + my_qh) * 128ul;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 16u; ++di) {
                const uint col = di * 8u + fn;
                const float2 gv = *(const device float2*)(gate_in + out_off + col);
                const float v0  = (O_acc[di].thread_elements()[0] * inv_l) * sigmoid_f32(gv.x);
                const float v1  = (O_acc[di].thread_elements()[1] * inv_l) * sigmoid_f32(gv.y);
                *(device float2*)(out_or_part + out_off + col) = float2(v0, v1);
            }
        } else {
            const ulong slot_id = (ulong(my_qt) * p.Hq + my_qh) * p.num_splits + split_idx;
            if (fn == 0u) part_lse[slot_id] = valid_l ? (row_max + log2(row_sum)) : -INFINITY;
            if (valid_l) {
                device float* po = out_or_part + slot_id * 128ul;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 16u; ++di) {
                    const uint col = di * 8u + fn;
                    *(device float2*)(po + col) = float2(O_acc[di].thread_elements()[0] * inv_l,
                                                         O_acc[di].thread_elements()[1] * inv_l);
                }
            }
        }
    }
}

// ============================================================================
// MoE router: top-K expert selection (K <= 8)
//    router_logits: f32 [M, 128], gate_bias: f32 [128]
//    top_idx: uint [M, 8], top_w: f32 [M, 8]
// ============================================================================

struct RouterParams {
    uint  M;
    uint  D;           // 2304
    uint  E;           // 128
    uint  K;           // 8
    float route_scale; // 8.0
};

// Parallel 1-simdgroup-per-token top-K selection (4 tokens per 128-thread TG, 0 TG mem, 0 barriers!).
// Bit-for-bit identical tie-breaking (smaller expert index wins) to the serial reference.
// Grid: (ceil_div(M, 4), 1, 1), TG: (128, 1, 1)
kernel void inkling_router_topk_select(
    const device float* router_logits [[buffer(0)]],
    const device float* gate_bias     [[buffer(1)]],
    device uint*        top_idx       [[buffer(2)]],
    device float*       top_w         [[buffer(3)]],
    constant RouterParams& p          [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid * 4u + sg;
    if (row >= p.M) return;

    const device float* rl_row = router_logits + ulong(row) * p.E;
    const uint e0 = lane, e1 = lane + 32u, e2 = lane + 64u, e3 = lane + 96u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float b0 = -INFINITY, b1 = -INFINITY, b2 = -INFINITY, b3 = -INFINITY;
    bool  u0 = (e0 >= p.E), u1 = (e1 >= p.E), u2 = (e2 >= p.E), u3 = (e3 >= p.E);

    if (!u0) { const float rl = rl_row[e0], gb = gate_bias[e0]; s0 = is_finite_f32(rl) ? sigmoid_f32(rl) : 0.0f; b0 = (is_finite_f32(rl) && is_finite_f32(gb)) ? (s0 + gb) : -INFINITY; }
    if (!u1) { const float rl = rl_row[e1], gb = gate_bias[e1]; s1 = is_finite_f32(rl) ? sigmoid_f32(rl) : 0.0f; b1 = (is_finite_f32(rl) && is_finite_f32(gb)) ? (s1 + gb) : -INFINITY; }
    if (!u2) { const float rl = rl_row[e2], gb = gate_bias[e2]; s2 = is_finite_f32(rl) ? sigmoid_f32(rl) : 0.0f; b2 = (is_finite_f32(rl) && is_finite_f32(gb)) ? (s2 + gb) : -INFINITY; }
    if (!u3) { const float rl = rl_row[e3], gb = gate_bias[e3]; s3 = is_finite_f32(rl) ? sigmoid_f32(rl) : 0.0f; b3 = (is_finite_f32(rl) && is_finite_f32(gb)) ? (s3 + gb) : -INFINITY; }

    uint  my_idx = 0u;
    float my_sc  = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        float bv = -INFINITY, bs = 0.0f;
        uint  bi = 0xFFFFFFFFu;
        if (!u0) { bv = b0; bi = e0; bs = s0; }
        if (!u1 && (bi == 0xFFFFFFFFu || b1 > bv)) { bv = b1; bi = e1; bs = s1; }
        if (!u2 && (bi == 0xFFFFFFFFu || b2 > bv)) { bv = b2; bi = e2; bs = s2; }
        if (!u3 && (bi == 0xFFFFFFFFu || b3 > bv)) { bv = b3; bi = e3; bs = s3; }

        #pragma clang loop unroll(full)
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            const float os = simd_shuffle_xor(bs, off);
            if (oi < 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bs = os;
            }
        }
        if (bi == e0) u0 = true;
        else if (bi == e1) u1 = true;
        else if (bi == e2) u2 = true;
        else if (bi == e3) u3 = true;
        if (lane == k) { my_idx = bi; my_sc = bs; }
    }

    const float w_sum = simd_sum((lane < p.K) ? my_sc : 0.0f);
    if (lane < p.K) {
        const float inv = p.route_scale / (w_sum + 1e-20f);
        top_idx[ulong(row) * p.K + lane] = my_idx;
        top_w[ulong(row) * p.K + lane]   = my_sc * inv;
    }
}

// ============================================================================
// NVFP4 / MXFP8 activation rounding
//    Given x[rows, width], writes rounded[rows, width] and, for NVFP4, outer[rows] = peak/1536
// ============================================================================

inline float ink_e4m3_round(float x) {
    float a = min(abs(x), 448.0f);
    float unit = ldexp(1.0f, max(-9, ilogb(max(a, 0.015625f)) - 3));
    return copysign(rint(a / unit) * unit, x);
}

inline float ink_e2m1_round(float x) {
    float a = abs(x);
    float y = (a > 5.0f) ? 6.0f : (a >= 3.5f) ? 4.0f : (a > 2.5f) ? 3.0f :
              (a >= 1.75f) ? 2.0f : (a > 1.25f) ? 1.5f : (a >= 0.75f) ? 1.0f :
              (a > 0.25f) ? 0.5f : 0.0f;
    return copysign(y, x);
}

struct ActQuantParams {
    uint rows;
    uint width;
};

kernel void inkling_quant_act_unified(
    const device float* x      [[buffer(0)]],
    device float*       q_out  [[buffer(1)]],
    constant ActQuantParams& p [[buffer(2)]],
    device float*       outer  [[buffer(3), function_constant(FC_INK_NVFP4)]], // [rows]
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    const device float* xr = x + (ulong)row * p.width;
    device float* qr = q_out + (ulong)row * p.width;
    threadgroup float s_max[32];

    if (FC_INK_MXFP8) {
        const float min_normal = as_type<float>(0x00800000u); // 2^-126: keeps sc from flushing to 0 (0/0 = NaN)
        for (uint base = 0u; base < p.width; base += tg_size) {
            uint i = base + tid;
            float raw = (i < p.width) ? xr[i] : 0.0f;
            float v = is_finite_f32(raw) ? raw : 0.0f;
            float top = simd_max(abs(v));
            float sc = (top > 0.0f) ? max(exp2(ceil(log2(top / 448.0f))), min_normal) : 1.0f;
            if (i < p.width) {
                qr[i] = ink_e4m3_round(v / sc) * sc;
            }
        }
        return;
    }

    // NVFP4: find the row peak. ink_is_finite tests the bits, so NaN and Inf are skipped under fast-math too.
    float local_max = 0.0f;
    for (uint i = tid; i < p.width; i += tg_size) {
        float ax = abs(xr[i]);
        if (ink_is_finite(ax)) local_max = max(local_max, ax);
    }
    local_max = simd_max(local_max);
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) s_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float min_peak = 1e-30f; // below this out_sc can flush to 0 and encoder overflow to +Inf (0 * Inf = NaN)
    if (sg == 0u) {
        uint nsg = tg_size >> 5;
        float m = simd_max((lane < nsg) ? s_max[lane] : 0.0f);
        if (lane == 0u) {
            s_max[0] = m;
            outer[row] = (m >= min_peak) ? (m / 1536.0f) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float peak = s_max[0];
    if (!(peak >= min_peak)) {
        for (uint i = tid; i < p.width; i += tg_size) {
            qr[i] = 0.0f;
        }
        return;
    }

    float out_sc = peak / 1536.0f;
    float encoder = 1536.0f / peak;

    // Quantize in blocks of 16 elements (half a simdgroup). Every thread runs the same iterations, so
    // simd_shuffle_xor / simd_shuffle never run in a simdgroup where some lanes have left the loop.
    uint first = lane & 16u;
    for (uint base = 0u; base < p.width; base += tg_size) {
        uint i = base + tid;
        float v = (i < p.width) ? xr[i] : 0.0f;
        if (!ink_is_finite(v)) v = 0.0f;
        float top = abs(v);
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 2));
        top = max(top, simd_shuffle_xor(top, 4));
        top = max(top, simd_shuffle_xor(top, 8));

        float s6 = ink_e4m3_round(top * (encoder / 6.0f));
        float s4 = ink_e4m3_round(top * (encoder / 4.0f));
        float d6 = s6 * out_sc;
        float d4 = s4 * out_sc;
        float a = (d6 > 0.0f) ? (ink_e2m1_round(v / d6) * s6) : 0.0f;
        float b = (d4 > 0.0f) ? (ink_e2m1_round(v / d4) * s4) : 0.0f;
        float ae = (i < p.width) ? abs(a * out_sc - v) : 0.0f;
        float be = (i < p.width) ? abs(b * out_sc - v) : 0.0f;
        ae += simd_shuffle_xor(ae, 1); be += simd_shuffle_xor(be, 1);
        ae += simd_shuffle_xor(ae, 2); be += simd_shuffle_xor(be, 2);
        ae += simd_shuffle_xor(ae, 4); be += simd_shuffle_xor(be, 4);
        ae += simd_shuffle_xor(ae, 8); be += simd_shuffle_xor(be, 8);
        const bool use_b = (simd_shuffle(be, first) < simd_shuffle(ae, first));
        if (i < p.width) {
            qr[i] = use_b ? b : a;
        }
    }
}

// ============================================================================
// MoE W13 + softcapped SwiGLU, NVFP4 or MXFP8
//     FC_INK_MXFP8=false: NVFP4 (FP4 E2M1, one FP8 E4M3 scale per 16 weights, amax/denom/x_outer)
//     FC_INK_MXFP8=true:  MXFP8 (FP8 E4M3, one E8M0 scale per 32 weights)
// ============================================================================

struct MoeNvfp4Params {
    uint  M;
    uint  D;        // 2304
    uint  I;        // 1152
    uint  K_top;    // 8
    float gate_cap; // 4.0
    float up_cap;   // 25.0
    uint  use_act_quant; // 1 = multiply by x_outer[row]; 0 = direct FP32 x
};

kernel void inkling_moe_w13_swiglu_unified(
    const device uchar* w13_w     [[buffer(0)]],
    const device uchar* w13_scale [[buffer(1)]],
    const device float* x_in      [[buffer(2)]], // [M, D] (quantized or raw f32)
    const device uint*  top_idx   [[buffer(3)]], // [M, 8]
    device float*       mid_out   [[buffer(4)]], // [M, 8, I]
    constant MoeNvfp4Params& p    [[buffer(5)]],
    const device float* w13_amax  [[buffer(6), function_constant(FC_INK_NVFP4)]],
    const device float* w13_denom [[buffer(7), function_constant(FC_INK_NVFP4)]],
    const device float* x_outer   [[buffer(8), function_constant(FC_INK_NVFP4)]], // [M]
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    uint slot = tgid.y; // 0 .. M*K_top - 1
    if (slot >= p.M * p.K_top) return;
    uint row = slot / p.K_top;
    uint e   = top_idx[slot];

    // Each simdgroup computes 4 intermediate units (j0..j0+3), 8 rows of w13. 4 simdgroups: 16 units per threadgroup.
    uint j0 = (tgid.x * 4u + sg) * 4u;
    if (j0 >= p.I) return;
    uint tj = min(4u, p.I - j0);

    uint row_words = FC_INK_MXFP8 ? (p.D >> 2) : (p.D >> 3);
    uint row_grps  = FC_INK_MXFP8 ? (p.D >> 5) : (p.D >> 4);
    ulong e_w_base = (ulong)e * (2u * p.I) * row_words;
    ulong e_s_base = (ulong)e * (2u * p.I) * row_grps;
    const device float* xp = x_in + (ulong)row * p.D;

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (FC_INK_MXFP8) {
        for (uint wi = lane * 2u; wi < row_words; wi += 64u) {
            uint k0 = wi << 2;
            uint grp = wi >> 3;
            float4 x0 = *((const device float4*)(xp + k0));
            float4 x1 = *((const device float4*)(xp + k0 + 4u));

            for (uint jj = 0; jj < tj; jj++) {
                uint row_g = 2u * (j0 + jj);
                uint row_u = row_g + 1u;
                {
                    uint2 q = ink_load_u32x2(w13_w, e_w_base + (ulong)row_g * row_words + wi);
                    float sc = e8m0_to_f32(w13_scale[e_s_base + (ulong)row_g * row_grps + grp]);
                    g_acc[jj] = fma(ink_dot_fp8x8(q, x0, x1), sc, g_acc[jj]);
                }
                {
                    uint2 q = ink_load_u32x2(w13_w, e_w_base + (ulong)row_u * row_words + wi);
                    float sc = e8m0_to_f32(w13_scale[e_s_base + (ulong)row_u * row_grps + grp]);
                    u_acc[jj] = fma(ink_dot_fp8x8(q, x0, x1), sc, u_acc[jj]);
                }
            }
        }
    } else {
        for (uint grp = lane; grp < row_grps; grp += 32u) {
            uint k0 = grp << 4;
            uint w0 = grp << 1;
            float4 x0 = *((const device float4*)(xp + k0));
            float4 x1 = *((const device float4*)(xp + k0 + 4u));
            float4 x2 = *((const device float4*)(xp + k0 + 8u));
            float4 x3 = *((const device float4*)(xp + k0 + 12u));

            for (uint jj = 0; jj < tj; jj++) {
                uint row_g = 2u * (j0 + jj);
                uint row_u = row_g + 1u;
                {
                    uint2 q = ink_load_u32x2(w13_w, e_w_base + (ulong)row_g * row_words + w0);
                    float sc = fp8_e4m3_to_f32(w13_scale[e_s_base + (ulong)row_g * row_grps + grp]);
                    g_acc[jj] = fma(ink_dot_fp4x16(q, x0, x1, x2, x3), sc, g_acc[jj]);
                }
                {
                    uint2 q = ink_load_u32x2(w13_w, e_w_base + (ulong)row_u * row_words + w0);
                    float sc = fp8_e4m3_to_f32(w13_scale[e_s_base + (ulong)row_u * row_grps + grp]);
                    u_acc[jj] = fma(ink_dot_fp4x16(q, x0, x1, x2, x3), sc, u_acc[jj]);
                }
            }
        }
    }

    float outer = FC_INK_MXFP8 ? 1.0f : ((w13_amax[e] / w13_denom[0]) * (p.use_act_quant ? x_outer[row] : 1.0f));
    for (uint jj = 0; jj < tj; jj++) {
        float g = FC_INK_MXFP8 ? simd_sum(g_acc[jj]) : (simd_sum(g_acc[jj]) * outer);
        float u = FC_INK_MXFP8 ? simd_sum(u_acc[jj]) : (simd_sum(u_acc[jj]) * outer);
        if (lane == 0u) {
            float act = (p.gate_cap * safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
                      * (p.up_cap   * safe_tanh(u / p.up_cap));
            mid_out[(ulong)slot * p.I + (j0 + jj)] = act;
        }
    }
}

// ============================================================================
// MoE W2 + weighted reduction across the K_top experts, NVFP4 or MXFP8
// ============================================================================

kernel void inkling_moe_w2_combine_unified(
    const device uchar* w2_w      [[buffer(0)]],
    const device uchar* w2_scale  [[buffer(1)]],
    const device float* mid_in    [[buffer(2)]], // [M, 8, I]
    const device uint*  top_idx   [[buffer(3)]], // [M, 8]
    const device float* top_w     [[buffer(4)]], // [M, 8]
    device float*       out       [[buffer(5)]], // [M, D]
    constant MoeNvfp4Params& p    [[buffer(6)]],
    const device float* w2_amax   [[buffer(7), function_constant(FC_INK_NVFP4)]],
    const device float* w2_denom  [[buffer(8), function_constant(FC_INK_NVFP4)]],
    const device float* mid_outer [[buffer(9), function_constant(FC_INK_NVFP4)]], // [M, 8]
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.D) return;
    uint tn = min(4u, p.D - o0);

    uint row_words = FC_INK_MXFP8 ? (p.I >> 2) : (p.I >> 3);
    uint row_grps  = FC_INK_MXFP8 ? (p.I >> 5) : (p.I >> 4);
    float denom = FC_INK_MXFP8 ? 1.0f : w2_denom[0];

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.K_top; k++) {
        uint slot = row * p.K_top + k;
        uint e    = top_idx[slot];
        float rw  = top_w[slot];
        float eff_scale = FC_INK_MXFP8
            ? rw
            : (rw * (w2_amax[e] / denom) * (p.use_act_quant ? mid_outer[slot] : 1.0f));

        ulong e_w_base = (ulong)e * p.D * row_words;
        ulong e_s_base = (ulong)e * p.D * row_grps;
        const device float* mp = mid_in + (ulong)slot * p.I;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (FC_INK_MXFP8) {
            for (uint wi = lane * 2u; wi < row_words; wi += 64u) {
                uint k0 = wi << 2;
                uint grp = wi >> 3;
                float4 m0 = *((const device float4*)(mp + k0));
                float4 m1 = *((const device float4*)(mp + k0 + 4u));

                for (uint rr = 0; rr < tn; rr++) {
                    uint o = o0 + rr;
                    uint2 q = ink_load_u32x2(w2_w, e_w_base + (ulong)o * row_words + wi);
                    float sc = e8m0_to_f32(w2_scale[e_s_base + (ulong)o * row_grps + grp]);
                    acc[rr] = fma(ink_dot_fp8x8(q, m0, m1), sc, acc[rr]);
                }
            }
        } else {
            for (uint grp = lane; grp < row_grps; grp += 32u) {
                uint k0 = grp << 4;
                uint w0 = grp << 1;
                float4 m0 = *((const device float4*)(mp + k0));
                float4 m1 = *((const device float4*)(mp + k0 + 4u));
                float4 m2 = *((const device float4*)(mp + k0 + 8u));
                float4 m3 = *((const device float4*)(mp + k0 + 12u));

                for (uint rr = 0; rr < tn; rr++) {
                    uint o = o0 + rr;
                    uint2 q = ink_load_u32x2(w2_w, e_w_base + (ulong)o * row_words + w0);
                    float sc = fp8_e4m3_to_f32(w2_scale[e_s_base + (ulong)o * row_grps + grp]);
                    acc[rr] = fma(ink_dot_fp4x16(q, m0, m1, m2, m3), sc, acc[rr]);
                }
            }
        }
        for (uint rr = 0; rr < tn; rr++) {
            total[rr] = fma(acc[rr], eff_scale, total[rr]);
        }
    }

    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(total[rr]);
        if (lane == 0u) {
            out[(ulong)row * p.D + (o0 + rr)] = v;
        }
    }
}

// ============================================================================
// Final logit softcap: cap * tanh(logits / cap)
// ============================================================================

struct SoftcapParams {
    uint  N;
    float cap;
};

kernel void inkling_logit_softcap(
    device float*            logits [[buffer(0)]],
    constant SoftcapParams&  p      [[buffer(1)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    logits[gid] = p.cap * safe_tanh(logits[gid] / p.cap);
}

// ============================================================================
// Expert-grouped MoE prefill (M >= 4): each expert's weights are read once
//     for every batch of up to 8 tokens assigned to that expert.
// ============================================================================

struct MoeGroupParams {
    uint total_slots; // M * K_top
    uint E;           // 128
};

// Bucket sort of the slots by expert: one threadgroup of 128 threads, one thread per expert, no atomics.
kernel void inkling_moe_group_sort(
    const device uint* top_idx      [[buffer(0)]],
    device uint*       exp_count    [[buffer(1)]], // [128]
    device uint*       exp_offset   [[buffer(2)]], // [128]
    device uint*       sorted_slots [[buffer(3)]], // [M * 8]
    constant MoeGroupParams& p      [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_cnt[128];
    threadgroup uint s_off[128];

    uint cnt = 0u;
    if (tid < p.E) {
        for (uint s = 0; s < p.total_slots; s++) {
            if (top_idx[s] == tid) cnt++;
        }
        s_cnt[tid] = cnt;
        exp_count[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        for (uint e = 0; e < p.E; e++) {
            s_off[e] = running;
            exp_offset[e] = running;
            running += s_cnt[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.E && cnt > 0u) {
        uint pos = s_off[tid];
        for (uint s = 0; s < p.total_slots; s++) {
            if (top_idx[s] == tid) {
                sorted_slots[pos++] = s;
            }
        }
    }
}

// ============================================================================
// Expert-grouped MoE prefill, tiled on simdgroup_half8x8
// BM=8 tokens per expert, BN=32 outputs, BK=32. 128 threads (4 simdgroups), about 3.9 KB of threadgroup memory.
// Grid: (ceil(2*I/32), E, 1) for w13, (ceil(D/32), E, 1) for w2; TG: (128, 1, 1)
// ============================================================================

kernel void inkling_moe_w13_grouped_unified(
    const device uchar* w13_w        [[buffer(0)]],
    const device uchar* w13_scale    [[buffer(1)]],
    const device float* x_in         [[buffer(2)]],
    const device uint*  exp_count    [[buffer(3)]],
    const device uint*  exp_offset   [[buffer(4)]],
    const device uint*  sorted_slots [[buffer(5)]],
    device float*       mid_out      [[buffer(6)]],
    constant MoeNvfp4Params& p       [[buffer(7)]],
    const device float* w13_amax     [[buffer(8),  function_constant(FC_INK_NVFP4)]],
    const device float* w13_denom    [[buffer(9),  function_constant(FC_INK_NVFP4)]],
    const device float* x_outer      [[buffer(10), function_constant(FC_INK_NVFP4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_count[e];
    if (cnt == 0u) return;

    uint n0 = tgid.x * 32u; // interleaved gate/up rows [n0 .. n0+31]
    uint twoI = 2u * p.I;
    if (n0 >= twoI) return;

    uint start = exp_offset[e];
    uint row_words = FC_INK_MXFP8 ? (p.D >> 2) : (p.D >> 3);
    uint row_grps  = FC_INK_MXFP8 ? (p.D >> 5) : (p.D >> 4);
    ulong e_w_base = (ulong)e * twoI * row_words;
    ulong e_s_base = (ulong)e * twoI * row_grps;
    float w_outer  = FC_INK_MXFP8 ? 1.0f : (w13_amax[e] / w13_denom[0]);

    alignas(16) threadgroup half  sA[8][36];
    alignas(16) threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];
    threadgroup uint  s_slots[8];
    threadgroup uint  s_rows[8];

    uint r_loc = tid >> 2;        // 0..31 (n_loc)
    uint c_blk = (tid & 3u) * 8u; // 0, 8, 16, 24 (k_loc)
    uint ab    = tid >> 4;        // 0..7 (token b)
    uint ak    = (tid & 15u) * 2u;// 0..30 (k_loc for sA)

    for (uint base = 0; base < cnt; base += 8u) {
        uint tb = min(8u, cnt - base);
        if (tid < tb) {
            uint sl = sorted_slots[start + base + tid];
            s_slots[tid] = sl;
            s_rows[tid]  = sl / p.K_top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0; k0 < p.D; k0 += 32u) {
            if (ab < tb) {
                const device float* xp = x_in + (ulong)s_rows[ab] * p.D + k0 + ak;
                sA[ab][ak + 0u] = clamp_f16(xp[0]);
                sA[ab][ak + 1u] = clamp_f16(xp[1]);
            } else {
                sA[ab][ak + 0u] = half(0.0h);
                sA[ab][ak + 1u] = half(0.0h);
            }

            uint gn = n0 + r_loc;
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
            if (gn < twoI) {
                if (FC_INK_MXFP8) {
                    uint wi  = (k0 >> 2) + (tid & 3u) * 2u;
                    uint grp = k0 >> 5;
                    uint2 q  = ink_load_u32x2(w13_w, e_w_base + (ulong)gn * row_words + wi);
                    uint q0 = q.x, q1 = q.y;
                    float sc = e8m0_to_f32(w13_scale[e_s_base + (ulong)gn * row_grps + grp]);
                    sb_dst[0] = clamp_f16x4(float4(fp8_e4m3_to_f32(uchar(q0))        * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 8))   * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 16))  * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 24))  * sc));
                    sb_dst[1] = clamp_f16x4(float4(fp8_e4m3_to_f32(uchar(q1))        * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 8))   * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 16))  * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 24))  * sc));
                } else {
                    uint wi  = (k0 >> 3) + (tid & 3u);
                    uint grp = (k0 + c_blk) >> 4;
                    uint q   = ink_load_u32(w13_w, e_w_base + (ulong)gn * row_words + wi);
                    float sc = fp8_e4m3_to_f32(w13_scale[e_s_base + (ulong)gn * row_grps + grp]);
                    sb_dst[0] = clamp_f16x4(float4(fp4_e2m1_to_f32(q)        * sc,
                                                   fp4_e2m1_to_f32(q >> 4)   * sc,
                                                   fp4_e2m1_to_f32(q >> 8)   * sc,
                                                   fp4_e2m1_to_f32(q >> 12)  * sc));
                    sb_dst[1] = clamp_f16x4(float4(fp4_e2m1_to_f32(q >> 16)  * sc,
                                                   fp4_e2m1_to_f32(q >> 20)  * sc,
                                                   fp4_e2m1_to_f32(q >> 24)  * sc,
                                                   fp4_e2m1_to_f32(q >> 28)  * sc));
                }
            } else {
                sb_dst[0] = half4(0.0h);
                sb_dst[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &sA[0][kk], 36);
                simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &sOut[0][sg * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128 threads: 8 tokens x 16 gate/up pairs.
        uint j_loc = tid & 15u;
        uint j_glob = (n0 >> 1) + j_loc;
        if (ab < tb && j_glob < p.I) {
            float g = sOut[ab][2u * j_loc + 0u];
            float u = sOut[ab][2u * j_loc + 1u];
            if (!FC_INK_MXFP8) {
                float outer = w_outer * (p.use_act_quant ? x_outer[s_rows[ab]] : 1.0f);
                g *= outer;
                u *= outer;
            }
            mid_out[(ulong)s_slots[ab] * p.I + j_glob] =
                (p.gate_cap * safe_tanh(g / p.gate_cap)) * sigmoid_f32(g) * (p.up_cap * safe_tanh(u / p.up_cap));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void inkling_moe_w2_grouped_unified(
    const device uchar* w2_w         [[buffer(0)]],
    const device uchar* w2_scale     [[buffer(1)]],
    const device float* mid_in       [[buffer(2)]],
    const device float* top_w        [[buffer(3)]],
    const device uint*  exp_count    [[buffer(4)]],
    const device uint*  exp_offset   [[buffer(5)]],
    const device uint*  sorted_slots [[buffer(6)]],
    device float*       slot_out     [[buffer(7)]],
    constant MoeNvfp4Params& p       [[buffer(8)]],
    const device float* w2_amax      [[buffer(9),  function_constant(FC_INK_NVFP4)]],
    const device float* w2_denom     [[buffer(10), function_constant(FC_INK_NVFP4)]],
    const device float* mid_outer    [[buffer(11), function_constant(FC_INK_NVFP4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_count[e];
    if (cnt == 0u) return;

    uint n0 = tgid.x * 32u;
    if (n0 >= p.D) return;

    uint start = exp_offset[e];
    uint row_words = FC_INK_MXFP8 ? (p.I >> 2) : (p.I >> 3);
    uint row_grps  = FC_INK_MXFP8 ? (p.I >> 5) : (p.I >> 4);
    ulong e_w_base = (ulong)e * p.D * row_words;
    ulong e_s_base = (ulong)e * p.D * row_grps;
    float w_outer  = FC_INK_MXFP8 ? 1.0f : (w2_amax[e] / w2_denom[0]);

    alignas(16) threadgroup half  sA[8][36];
    alignas(16) threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];
    threadgroup uint  s_slots[8];

    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;
    uint ab    = tid >> 4;
    uint ak    = (tid & 15u) * 2u;

    for (uint base = 0; base < cnt; base += 8u) {
        uint tb = min(8u, cnt - base);
        if (tid < tb) s_slots[tid] = sorted_slots[start + base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0; k0 < p.I; k0 += 32u) {
            if (ab < tb) {
                const device float* mp = mid_in + (ulong)s_slots[ab] * p.I + k0 + ak;
                sA[ab][ak + 0u] = clamp_f16(mp[0]);
                sA[ab][ak + 1u] = clamp_f16(mp[1]);
            } else {
                sA[ab][ak + 0u] = half(0.0h);
                sA[ab][ak + 1u] = half(0.0h);
            }

            uint gn = n0 + r_loc;
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
            if (gn < p.D) {
                if (FC_INK_MXFP8) {
                    uint wi  = (k0 >> 2) + (tid & 3u) * 2u;
                    uint grp = k0 >> 5;
                    uint2 q  = ink_load_u32x2(w2_w, e_w_base + (ulong)gn * row_words + wi);
                    uint q0 = q.x, q1 = q.y;
                    float sc = e8m0_to_f32(w2_scale[e_s_base + (ulong)gn * row_grps + grp]);
                    sb_dst[0] = clamp_f16x4(float4(fp8_e4m3_to_f32(uchar(q0))        * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 8))   * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 16))  * sc,
                                                   fp8_e4m3_to_f32(uchar(q0 >> 24))  * sc));
                    sb_dst[1] = clamp_f16x4(float4(fp8_e4m3_to_f32(uchar(q1))        * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 8))   * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 16))  * sc,
                                                   fp8_e4m3_to_f32(uchar(q1 >> 24))  * sc));
                } else {
                    uint wi  = (k0 >> 3) + (tid & 3u);
                    uint grp = (k0 + c_blk) >> 4;
                    uint q   = ink_load_u32(w2_w, e_w_base + (ulong)gn * row_words + wi);
                    float sc = fp8_e4m3_to_f32(w2_scale[e_s_base + (ulong)gn * row_grps + grp]);
                    sb_dst[0] = clamp_f16x4(float4(fp4_e2m1_to_f32(q)        * sc,
                                                   fp4_e2m1_to_f32(q >> 4)   * sc,
                                                   fp4_e2m1_to_f32(q >> 8)   * sc,
                                                   fp4_e2m1_to_f32(q >> 12)  * sc));
                    sb_dst[1] = clamp_f16x4(float4(fp4_e2m1_to_f32(q >> 16)  * sc,
                                                   fp4_e2m1_to_f32(q >> 20)  * sc,
                                                   fp4_e2m1_to_f32(q >> 24)  * sc,
                                                   fp4_e2m1_to_f32(q >> 28)  * sc));
                }
            } else {
                sb_dst[0] = half4(0.0h);
                sb_dst[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &sA[0][kk], 36);
                simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &sOut[0][sg * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ab < tb) {
            uint sl = s_slots[ab];
            float eff = FC_INK_MXFP8
                ? top_w[sl]
                : (top_w[sl] * w_outer * (p.use_act_quant ? mid_outer[sl] : 1.0f));
            if (n0 + ak + 0u < p.D) slot_out[(ulong)sl * p.D + n0 + ak + 0u] = sOut[ab][ak + 0u] * eff;
            if (n0 + ak + 1u < p.D) slot_out[(ulong)sl * p.D + n0 + ak + 1u] = sOut[ab][ak + 1u] * eff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void inkling_moe_reduce_slots(
    const device float* slot_out [[buffer(0)]], // [M * K_top, D]
    device float*       out      [[buffer(1)]], // [M, D]
    constant MoeNvfp4Params& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint row = gid.y;
    if (d >= p.D || row >= p.M) return;
    float sum = 0.0f;
    ulong base = (ulong)row * p.K_top * p.D + d;
    for (uint k = 0; k < p.K_top; k++) {
        sum += slot_out[base + (ulong)k * p.D];
    }
    out[(ulong)row * p.D + d] = sum;
}

// Vectorized FP32 float4 slot reduction for high-occupancy M=1..3 W2 slot decode.
// Grid: (ceil_div(D, 4), M, 1) threads
kernel void inkling_moe_reduce_slots_v4(
    const device float*      slot_out [[buffer(0)]], // [M * K_top, D]
    device float*            out      [[buffer(1)]], // [M, D]
    constant MoeNvfp4Params& p        [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint d4  = gid.x * 4u;
    const uint row = gid.y;
    if (d4 >= p.D || row >= p.M) return;
    const ulong base = ulong(row) * p.K_top * p.D + d4;
    if (d4 + 4u <= p.D) {
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < p.K_top; ++k) {
            sum += *(const device float4*)(slot_out + base + ulong(k) * p.D);
        }
        *(device float4*)(out + ulong(row) * p.D + d4) = sum;
    } else {
        for (uint j = 0u; d4 + j < p.D; ++j) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.K_top; ++k) sum += slot_out[base + j + ulong(k) * p.D];
            out[ulong(row) * p.D + d4 + j] = sum;
        }
    }
}

// Vectorized FP16 -> FP32 slot reduction for grp128_f16 MoE prefill (4x less bandwidth).
// Grid: (ceil_div(D, 4), M, 1) threads
kernel void inkling_moe_reduce_slots_f16(
    const device half*       slot_out [[buffer(0)]], // [M * K_top, D]
    device float*            out      [[buffer(1)]], // [M, D]
    constant MoeNvfp4Params& p        [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint d4  = gid.x * 4u;
    const uint row = gid.y;
    if (d4 >= p.D || row >= p.M) return;
    const ulong base = ulong(row) * p.K_top * p.D + d4;
    if (d4 + 4u <= p.D) {
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < p.K_top; ++k) {
            sum += float4(*(const device half4*)(slot_out + base + ulong(k) * p.D));
        }
        *(device float4*)(out + ulong(row) * p.D + d4) = sum;
    } else {
        for (uint j = 0u; d4 + j < p.D; ++j) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.K_top; ++k) sum += float(slot_out[base + j + ulong(k) * p.D]);
            out[ulong(row) * p.D + d4 + j] = sum;
        }
    }
}

// ============================================================================
// Inkling 2 Mini MTP drafter kernels
// ============================================================================

struct MtpMixParams {
    uint  M_out;
    uint  D;
    uint  row_offset;
    float eps;
    float b0;
    float b1;
    float b2;
    float b3;
};

kernel void inkling_mtp_mix_norm(
    const device float*  cap0   [[buffer(0)]],
    const device float*  cap1   [[buffer(1)]],
    const device float*  cap2   [[buffer(2)]],
    const device float*  cap3   [[buffer(3)]],
    const device uchar*  norm_w [[buffer(4)]],
    device float*        out    [[buffer(5)]],
    constant MtpMixParams& p    [[buffer(6)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.M_out) return;
    ulong src_off = (ulong)(row + p.row_offset) * p.D;
    device float* op = out + (ulong)row * p.D;

    float local_v[16];
    float sq = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = p.b0 * cap0[src_off + i] + p.b1 * cap1[src_off + i]
                + p.b2 * cap2[src_off + i] + p.b3 * cap3[src_off + i];
        local_v[k++] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_sum[32];
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) s_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = tg_size >> 5;
        float tot = simd_sum((lane < nsg) ? s_sum[lane] : 0.0f);
        if (lane == 0u) s_sum[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_sum[0];

    k = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        op[i] = local_v[k++] * inv_rms * ink_load_bf16(norm_w, i);
    }
}

struct MtpAttnParams {
    uint  M;
    uint  Hq;         // 24
    uint  Hkv;        // 8
    uint  D;          // 128
    uint  pos;        // RoPE start pos (observe: start_pos, propose: ctx_len)
    uint  ctx_len;    // number of committed tokens in draft KV cache
    uint  kv_cap;     // 1024 for sliding, max_seq for global
    uint  window;     // 1024 for sliding, 0 for global
    float eps;
    float rope_theta; // 1e6
    float scale;      // 1/sqrt(128)
};

// Per-head K RMSNorm and NeoX RoPE, then FP16 write of K and V to the draft context KV cache.
kernel void inkling_mtp_k_rope_write(
    const device float*  k_in    [[buffer(0)]],
    const device float*  v_in    [[buffer(1)]],
    const device uchar*  k_norm  [[buffer(2)]], // bf16 [D]
    device half*         k_cache [[buffer(3)]],
    device half*         v_cache [[buffer(4)]],
    constant MtpAttnParams& p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;

    ulong src_off = ((ulong)t * p.Hkv + h) * p.D;
    const device float* kp = k_in + src_off;
    const device float* vp = v_in + src_off;

    // 4 elements per lane for D=128. (lane, lane+64) and (lane+32, lane+96) are the NeoX RoPE pairs.
    float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
    float ksq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
    float inv = rsqrt(ksq / float(p.D) + p.eps);
    k0 *= inv * ink_load_bf16(k_norm, lane);
    k1 *= inv * ink_load_bf16(k_norm, lane + 32u);
    k2 *= inv * ink_load_bf16(k_norm, lane + 64u);
    k3 *= inv * ink_load_bf16(k_norm, lane + 96u);

    float seq_f = float(p.pos + t);
    float ang0 = seq_f * pow(p.rope_theta, -2.0f * float(lane) / float(p.D));
    float ang1 = seq_f * pow(p.rope_theta, -2.0f * float(lane + 32u) / float(p.D));
    float c0 = cos(ang0), s0 = sin(ang0);
    float c1 = cos(ang1), s1 = sin(ang1);

    float rk0 = k0 * c0 - k2 * s0;
    float rk2 = k2 * c0 + k0 * s0;
    float rk1 = k1 * c1 - k3 * s1;
    float rk3 = k3 * c1 + k1 * s1;

    uint seq_pos = p.pos + t;
    uint slot = (p.window > 0u) ? (seq_pos % p.kv_cap) : seq_pos;
    ulong dst_off = ((ulong)slot * p.Hkv + h) * p.D;
    device half* kdst = k_cache + dst_off;
    device half* vdst = v_cache + dst_off;

    kdst[lane]        = clamp_f16(rk0);
    kdst[lane + 32u]  = clamp_f16(rk1);
    kdst[lane + 64u]  = clamp_f16(rk2);
    kdst[lane + 96u]  = clamp_f16(rk3);

    vdst[lane]        = clamp_f16(vp[lane]);
    vdst[lane + 32u]  = clamp_f16(vp[lane + 32u]);
    vdst[lane + 64u]  = clamp_f16(vp[lane + 64u]);
    vdst[lane + 96u]  = clamp_f16(vp[lane + 96u]);
}

// Q/K RMSNorm, NeoX RoPE and V cast to half for the draft block, in one dispatch.
// Grid: (Hq + Hkv, M, 1), TG: (32, 1, 1)
kernel void inkling_mtp_qkv_rope_prep(
    const device float*  q_in   [[buffer(0)]],
    const device float*  k_in   [[buffer(1)]],
    const device float*  v_in   [[buffer(2)]],
    const device uchar*  q_norm [[buffer(3)]],
    const device uchar*  k_norm [[buffer(4)]],
    device float*        q_out  [[buffer(5)]],
    device half*         k_self [[buffer(6)]],
    device half*         v_self [[buffer(7)]],
    constant MtpAttnParams& p   [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint t = tgid.y;
    if (t >= p.M) return;

    float seq_f = float(p.pos + t);
    float ang0 = seq_f * pow(p.rope_theta, -2.0f * float(lane) / float(p.D));
    float ang1 = seq_f * pow(p.rope_theta, -2.0f * float(lane + 32u) / float(p.D));
    float c0 = cos(ang0), s0 = sin(ang0);
    float c1 = cos(ang1), s1 = sin(ang1);

    if (tgid.x < p.Hq) {
        uint h = tgid.x;
        ulong off = ((ulong)t * p.Hq + h) * p.D;
        const device float* qp = q_in + off;
        float q0 = qp[lane], q1 = qp[lane + 32u], q2 = qp[lane + 64u], q3 = qp[lane + 96u];
        float inv = rsqrt(simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3)))) / float(p.D) + p.eps);
        q0 *= inv * ink_load_bf16(q_norm, lane);
        q1 *= inv * ink_load_bf16(q_norm, lane + 32u);
        q2 *= inv * ink_load_bf16(q_norm, lane + 64u);
        q3 *= inv * ink_load_bf16(q_norm, lane + 96u);

        device float* qd = q_out + off;
        qd[lane]       = q0 * c0 - q2 * s0;
        qd[lane + 32u] = q1 * c1 - q3 * s1;
        qd[lane + 64u] = q2 * c0 + q0 * s0;
        qd[lane + 96u] = q3 * c1 + q1 * s1;
    } else {
        uint h = tgid.x - p.Hq;
        if (h >= p.Hkv) return;
        ulong off = ((ulong)t * p.Hkv + h) * p.D;
        const device float* kp = k_in + off;
        const device float* vp = v_in + off;
        float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
        float inv = rsqrt(simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3)))) / float(p.D) + p.eps);
        k0 *= inv * ink_load_bf16(k_norm, lane);
        k1 *= inv * ink_load_bf16(k_norm, lane + 32u);
        k2 *= inv * ink_load_bf16(k_norm, lane + 64u);
        k3 *= inv * ink_load_bf16(k_norm, lane + 96u);

        device half* kd = k_self + off;
        device half* vd = v_self + off;
        kd[lane]       = clamp_f16(k0 * c0 - k2 * s0);
        kd[lane + 32u] = clamp_f16(k1 * c1 - k3 * s1);
        kd[lane + 64u] = clamp_f16(k2 * c0 + k0 * s0);
        kd[lane + 96u] = clamp_f16(k3 * c1 + k1 * s1);

        vd[lane]       = clamp_f16(vp[lane]);
        vd[lane + 32u] = clamp_f16(vp[lane + 32u]);
        vd[lane + 64u] = clamp_f16(vp[lane + 64u]);
        vd[lane + 96u] = clamp_f16(vp[lane + 96u]);
    }
}

// GQA over [ctx_kv, self_kv] with no mask: each row of the draft block attends to all M rows of the block.
kernel void inkling_mtp_attn(
    const device float* q_in    [[buffer(0)]],
    const device half*  k_ctx   [[buffer(1)]],
    const device half*  v_ctx   [[buffer(2)]],
    const device half*  k_self  [[buffer(3)]],
    const device half*  v_self  [[buffer(4)]],
    device float*       out     [[buffer(5)]],
    constant MtpAttnParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    uint hkv = h / (p.Hq / p.Hkv);
    ulong q_off = ((ulong)t * p.Hq + h) * p.D;
    const device float* qp = q_in + q_off;
    device float* op = out + q_off;

    float q0 = qp[lane], q1 = qp[lane + 32u], q2 = qp[lane + 64u], q3 = qp[lane + 96u];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    ulong kv_stride = (ulong)p.Hkv * p.D;
    ulong head_off  = (ulong)hkv * p.D;

    uint k_start = (p.window > 0u && p.ctx_len > p.window) ? (p.ctx_len - p.window) : 0u;
    for (uint kpos = k_start; kpos < p.ctx_len; kpos++) {
        uint slot = (p.window > 0u) ? (kpos % p.kv_cap) : kpos;
        const device half* kp = k_ctx + (ulong)slot * kv_stride + head_off;
        float dot = fma(q0, float(kp[lane]),
                    fma(q1, float(kp[lane + 32u]),
                    fma(q2, float(kp[lane + 64u]),
                        q3 * float(kp[lane + 96u]))));
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float beta  = exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;

        const device half* vp = v_ctx + (ulong)slot * kv_stride + head_off;
        a0 = fma(a0, alpha, beta * float(vp[lane]));
        a1 = fma(a1, alpha, beta * float(vp[lane + 32u]));
        a2 = fma(a2, alpha, beta * float(vp[lane + 64u]));
        a3 = fma(a3, alpha, beta * float(vp[lane + 96u]));
    }

    for (uint s = 0; s < p.M; s++) {
        const device half* kp = k_self + (ulong)s * kv_stride + head_off;
        float dot = fma(q0, float(kp[lane]),
                    fma(q1, float(kp[lane + 32u]),
                    fma(q2, float(kp[lane + 64u]),
                        q3 * float(kp[lane + 96u]))));
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float beta  = exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;

        const device half* vp = v_self + (ulong)s * kv_stride + head_off;
        a0 = fma(a0, alpha, beta * float(vp[lane]));
        a1 = fma(a1, alpha, beta * float(vp[lane + 32u]));
        a2 = fma(a2, alpha, beta * float(vp[lane + 64u]));
        a3 = fma(a3, alpha, beta * float(vp[lane + 96u]));
    }

    float inv_l = 1.0f / l_sum;
    op[lane]        = a0 * inv_l;
    op[lane + 32u]  = a1 * inv_l;
    op[lane + 64u]  = a2 * inv_l;
    op[lane + 96u]  = a3 * inv_l;
}

// High-occupancy Split-K GQA-3 FlashDecoding for MTP drafter over [ctx_kv, self_kv] (D = 128).
// Grid: (Hkv, B, num_splits), TG: (128, 1, 1)
kernel void inkling_mtp_attn_splitk(
    const device float* q_in        [[buffer(0)]],
    const device half*  k_ctx       [[buffer(1)]],
    const device half*  v_ctx       [[buffer(2)]],
    const device half*  k_self      [[buffer(3)]],
    const device half*  v_self      [[buffer(4)]],
    device float*       out_or_part [[buffer(5)]],
    device float*       part_lse    [[buffer(6)]],
    constant MtpAttnParams& p       [[buffer(7)]],
    constant uint&      num_splits  [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint hkv       = tgid.x;
    const uint t         = tgid.y;
    const uint split_idx = tgid.z;
    if (hkv >= p.Hkv || t >= p.M || split_idx >= num_splits) return;

    constexpr uint GQA = 3u;
    const uint d4 = lane * 4u;
    const float q_scale = p.scale * kInkLog2E;

    float4 q[GQA];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < GQA; ++g) {
        const uint h = hkv * GQA + g;
        q[g] = (*(const device float4*)(q_in + (ulong(t) * p.Hq + h) * 128ul + d4)) * q_scale;
    }

    const uint k_start = (p.window > 0u && p.ctx_len > p.window) ? (p.ctx_len - p.window) : 0u;
    const uint n_ctx   = (p.ctx_len > k_start) ? (p.ctx_len - k_start) : 0u;
    const uint total_k = n_ctx + p.M;

    const uint per_s = (total_k + num_splits - 1u) / num_splits;
    const uint s_lo  = min(total_k, split_idx * per_s);
    const uint s_hi  = min(total_k, s_lo + per_s);

    const ulong kv_stride = ulong(p.Hkv) * 128ul;
    const ulong head_off  = ulong(hkv) * 128ul;

    float m_max[GQA] = {-INFINITY, -INFINITY, -INFINITY};
    float l_sum[GQA] = {0.0f, 0.0f, 0.0f};
    float4 acc[GQA]  = {float4(0.0f), float4(0.0f), float4(0.0f)};

    // Context tokens within this split
    const uint ctx_hi = min(s_hi, n_ctx);
    for (uint idx = s_lo + sg; idx < ctx_hi; idx += 4u) {
        const uint kpos = k_start + idx;
        const uint slot = (p.window > 0u) ? (kpos % p.kv_cap) : kpos;
        const ulong kv_off = ulong(slot) * kv_stride + head_off + d4;
        const float4 kf = float4(*(const device half4*)(k_ctx + kv_off));
        const float4 vf = float4(*(const device half4*)(v_ctx + kv_off));
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < GQA; ++g) {
            const float sc = simd_sum(dot(q[g], kf));
            const float m_new = max(m_max[g], sc);
            const float alpha = (m_max[g] > -INFINITY) ? exp2(m_max[g] - m_new) : 0.0f;
            const float beta  = exp2(sc - m_new);
            l_sum[g] = fma(l_sum[g], alpha, beta);
            m_max[g] = m_new;
            acc[g]   = fma(acc[g], float4(alpha), float4(beta) * vf);
        }
    }

    // Self-block tokens within this split
    const uint self_lo = max(s_lo, n_ctx);
    for (uint idx = self_lo + sg; idx < s_hi; idx += 4u) {
        const uint s = idx - n_ctx;
        const ulong kv_off = ulong(s) * kv_stride + head_off + d4;
        const float4 kf = float4(*(const device half4*)(k_self + kv_off));
        const float4 vf = float4(*(const device half4*)(v_self + kv_off));
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < GQA; ++g) {
            const float sc = simd_sum(dot(q[g], kf));
            const float m_new = max(m_max[g], sc);
            const float alpha = (m_max[g] > -INFINITY) ? exp2(m_max[g] - m_new) : 0.0f;
            const float beta  = exp2(sc - m_new);
            l_sum[g] = fma(l_sum[g], alpha, beta);
            m_max[g] = m_new;
            acc[g]   = fma(acc[g], float4(alpha), float4(beta) * vf);
        }
    }

    threadgroup float  s_m[12];
    threadgroup float  s_l[12];
    threadgroup float4 s_a[384]; // 3 * 4 * 32 * 16 = 6,144 B
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < GQA; ++g) {
        if (lane == 0u) { s_m[g * 4u + sg] = m_max[g]; s_l[g * 4u + sg] = l_sum[g]; }
        s_a[(g * 4u + sg) * 32u + lane] = acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < GQA) {
        const uint g = sg;
        const uint h = hkv * GQA + g;
        const float m_g = max(max(s_m[g * 4u + 0u], s_m[g * 4u + 1u]),
                              max(s_m[g * 4u + 2u], s_m[g * 4u + 3u]));
        if (num_splits == 1u) {
            float l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const float ms = s_m[g * 4u + s];
                if (ms > -INFINITY) {
                    const float w = exp2(ms - m_g);
                    l_tot = fma(w, s_l[g * 4u + s], l_tot);
                    a_tot = fma(float4(w), s_a[(g * 4u + s) * 32u + lane], a_tot);
                }
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            *(device float4*)(out_or_part + (ulong(t) * p.Hq + h) * 128ul + d4) = a_tot * inv_l;
        } else {
            const ulong slot_id = (ulong(t) * p.Hq + h) * num_splits + split_idx;
            if (m_g > -INFINITY) {
                float l_tot = 0.0f;
                float4 a_tot = float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = s_m[g * 4u + s];
                    if (ms > -INFINITY) {
                        const float w = exp2(ms - m_g);
                        l_tot = fma(w, s_l[g * 4u + s], l_tot);
                        a_tot = fma(float4(w), s_a[(g * 4u + s) * 32u + lane], a_tot);
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                *(device float4*)(out_or_part + slot_id * 128ul + d4) = a_tot * inv_l;
                if (lane == 0u) part_lse[slot_id] = (l_tot > 0.0f) ? (m_g + log2(l_tot)) : -INFINITY;
            } else {
                if (lane == 0u) part_lse[slot_id] = -INFINITY;
            }
        }
    }
}

kernel void inkling_mtp_attn_combine(
    const device float* part_o     [[buffer(0)]],
    const device float* part_lse   [[buffer(1)]],
    device float*       out        [[buffer(2)]],
    constant MtpAttnParams& p      [[buffer(3)]],
    constant uint&      num_splits [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    const uint d4 = lane * 4u;
    const ulong slot_base = (ulong(t) * p.Hq + h) * num_splits;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc  = float4(0.0f);

    for (uint s = 0u; s < num_splits; ++s) {
        const float lse = part_lse[slot_base + s];
        if (lse > -INFINITY) {
            const float m_new = max(m_max, lse);
            const float alpha = (m_max > -INFINITY) ? exp2(m_max - m_new) : 0.0f;
            const float beta  = exp2(lse - m_new);
            const float4 po   = *(const device float4*)(part_o + (slot_base + s) * 128ul + d4);
            acc   = fma(acc, float4(alpha), float4(beta) * po);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    *(device float4*)(out + (ulong(t) * p.Hq + h) * 128ul + d4) = acc * inv_l;
}

struct MtpAddNormParams {
    uint  M;
    uint  D;
    uint  has_res;   // 1 = summed = a + b, 0 = summed = a
    uint  write_sum; // 1 = store summed into sum_out
    float eps;
};

kernel void inkling_mtp_add_norm(
    const device float*  a        [[buffer(0)]],
    const device float*  b        [[buffer(1)]],
    const device uchar*  norm_w   [[buffer(2)]],
    device float*        sum_out  [[buffer(3)]],
    device float*        norm_out [[buffer(4)]],
    constant MtpAddNormParams& p  [[buffer(5)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    ulong off = (ulong)row * p.D;
    float local_v[16];
    float sq = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = p.has_res ? (a[off + i] + b[off + i]) : a[off + i];
        if (p.write_sum) sum_out[off + i] = v;
        local_v[k++] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_sum[32];
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) s_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = tg_size >> 5;
        float tot = simd_sum((lane < nsg) ? s_sum[lane] : 0.0f);
        if (lane == 0u) s_sum[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_sum[0];

    k = 0u;
    for (uint i = tid; i < p.D; i += tg_size) {
        norm_out[off + i] = local_v[k++] * inv_rms * ink_load_bf16(norm_w, i);
    }
}

kernel void inkling_mtp_fill_masks(
    const device uchar*  mask_embed [[buffer(0)]],
    device float*        h_block    [[buffer(1)]], // [B, D], rows 1..B-1 filled
    constant uint&       D          [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y + 1u; // 1..B-1
    if (d >= D || r >= 8u) return;
    h_block[(ulong)r * D + d] = ink_load_bf16(mask_embed, d);
}

struct MarkovPrepParams {
    uint rank;       // 256
    uint D;          // 2304
    uint step;       // 0..count-1
    uint prev_idx;   // index into tok_ring (0 = anchor, 1 = draft[0], ...)
    uint V;          // vocab size; bounds the token lookup
    uint block_size; // mtp_block_size_; bounds the h_final row
};

kernel void inkling_mtp_markov_prep(
    const device float*  state      [[buffer(0)]], // [rank]
    const device uchar*  markov_w1  [[buffer(1)]], // bf16 [vocab, rank]
    const device uint*   tok_ring   [[buffer(2)]], // [anchor, draft0, draft1, ...]
    const device float*  h_final    [[buffer(3)]], // [block_size, D] (reads row step+1)
    const device float*  markov_ctx [[buffer(4)]], // [D]
    device float*        rnn_in     [[buffer(5)]], // [2*rank + 2*D = 5120]
    constant MarkovPrepParams& p    [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total = 2u * p.rank + 2u * p.D;
    if (gid >= total) return;
    if (gid < p.rank) {
        rnn_in[gid] = (p.step == 0u) ? 0.0f : state[gid];
    } else if (gid < 2u * p.rank) {
        uint raw_tok = tok_ring[p.prev_idx];
        uint prev_tok = (raw_tok < p.V) ? raw_tok : 0u;
        rnn_in[gid] = ink_load_bf16(markov_w1, (ulong)prev_tok * p.rank + (gid - p.rank));
    } else if (gid < 2u * p.rank + p.D) {
        uint h_row = (p.step + 1u < p.block_size) ? (p.step + 1u) : (p.block_size - 1u);
        rnn_in[gid] = h_final[(ulong)h_row * p.D + (gid - 2u * p.rank)];
    } else {
        rnn_in[gid] = markov_ctx[gid - (2u * p.rank + p.D)];
    }
}

kernel void inkling_mtp_markov_gate(
    const device float*  rnn_out  [[buffer(0)]], // [3 * rank]
    const device uchar*  rnn_bias [[buffer(1)]], // bf16 [3 * rank]
    device float*        state    [[buffer(2)]], // [rank]
    device float*        signal   [[buffer(3)]], // [rank]
    constant uint&       rank     [[buffer(4)]],
    constant uint&       step     [[buffer(5)]],
    uint i                        [[thread_position_in_grid]]
) {
    if (i >= rank) return;
    float g = sigmoid_f32(rnn_out[i] + ink_load_bf16(rnn_bias, i));
    float c = safe_tanh(rnn_out[rank + i] + ink_load_bf16(rnn_bias, rank + i));
    float o = safe_tanh(rnn_out[2u * rank + i] + ink_load_bf16(rnn_bias, 2u * rank + i));
    float prev_s = (step == 0u) ? 0.0f : state[i];
    state[i]  = fma(g, prev_s, (1.0f - g) * c);
    signal[i] = o;
}

kernel void inkling_mtp_add_h_bias(
    const device float*  h_step   [[buffer(0)]], // [D]
    const device float*  proj_sig [[buffer(1)]], // [D]
    const device uchar*  bias     [[buffer(2)]], // bf16 [D]
    device float*        eff_h    [[buffer(3)]], // [D]
    constant uint&       D        [[buffer(4)]],
    uint i                        [[thread_position_in_grid]]
) {
    if (i >= D) return;
    eff_h[i] = h_step[i] + proj_sig[i] + ink_load_bf16(bias, i);
}

// ============================================================================
// BF16 linear and RMSNorm kernels that read weights at any byte offset
//     The host maps unaligned BF16 shards in place and makes no aligned copy.
// ============================================================================

struct InkQmmParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
};

struct InkNormParams {
    uint  M;
    uint  D;
    float eps;
};

kernel void inkling_rmsnorm_f32_bf16w(
    const device float*     X [[buffer(0)]],
    const device uchar*     W [[buffer(1)]],
    device float*           Y [[buffer(2)]],
    constant InkNormParams& p [[buffer(3)]],
    uint  row                 [[threadgroup_position_in_grid]],
    uint  tid                 [[thread_position_in_threadgroup]],
    uint  tg_size             [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D4 = p.D >> 2u;
    const device float4* xr4 = (const device float4*)(X + (ulong)row * p.D);
    device float4* yr4       = (device float4*)(Y + (ulong)row * p.D);

    float4 sq4 = float4(0.0f);
    for (uint i4 = tid; i4 < D4; i4 += tg_size) {
        const float4 v = xr4[i4];
        sq4 = fma(v, v, sq4);
    }
    const float sum_sq = simd_sum((sq4.x + sq4.y) + (sq4.z + sq4.w));

    threadgroup float shared_sums[32];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nsg = tg_size >> 5u;
    if (sg == 0u) {
        const float total = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
        if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 inv_rms = float4(shared_sums[0]);

    for (uint i4 = tid; i4 < D4; i4 += tg_size) {
        const uint i = i4 << 2u;
        const float4 nw = float4(ink_load_bf16(W, i + 0u), ink_load_bf16(W, i + 1u),
                                 ink_load_bf16(W, i + 2u), ink_load_bf16(W, i + 3u));
        yr4[i4] = xr4[i4] * inv_rms * nw;
    }
}

// High-occupancy small-batch (M <= 8) router GEMV (F32 or BF16 weights via FC_INK_W_F32).
// 1 expert row per simdgroup = 4 rows/TG -> 32 TGs for E=128, reads W ONCE across up to 4 rows, zero allocas!
// Grid: (ceil_div(N, 4), ceil_div(M, 4), 1), TG: (32, 4, 1)
kernel void inkling_router_gemv(
    const device uchar*    W [[buffer(0)]],
    const device float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkQmmParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 4u;
    const uint o  = tgid.x * 4u + sg;
    if (m0 >= p.M || o >= p.N) return;
    const uint tm = min(4u, p.M - m0);
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;

    const device float* x0 = X + ulong(m0 + 0u) * p.K;
    const device float* x1 = X + ulong(m0 + (tm > 1u ? 1u : 0u)) * p.K;
    const device float* x2 = X + ulong(m0 + (tm > 2u ? 2u : 0u)) * p.K;
    const device float* x3 = X + ulong(m0 + (tm > 3u ? 3u : 0u)) * p.K;

    float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
    const ulong wb_row = ulong(o) * p.K;
    for (uint k = lane * 4u; k + 4u <= p.K; k += 128u) {
        float4 wv;
        if (FC_INK_W_F32) {
            const uint4 u = ink_ld_w4(W + (wb_row + k) * 4ul, false, align_ctrl);
            wv = float4(as_type<float>(u.x), as_type<float>(u.y), as_type<float>(u.z), as_type<float>(u.w));
        } else {
            const uint2 u = ink_ld_w2(W + (wb_row + k) * 2ul, false, align_ctrl);
            wv = float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
        }
        d0 = fma(wv, *(const device float4*)(x0 + k), d0);
        if (tm > 1u) d1 = fma(wv, *(const device float4*)(x1 + k), d1);
        if (tm > 2u) d2 = fma(wv, *(const device float4*)(x2 + k), d2);
        if (tm > 3u) d3 = fma(wv, *(const device float4*)(x3 + k), d3);
    }
    const float v0 = simd_sum((d0.x + d0.y) + (d0.z + d0.w));
    const float v1 = (tm > 1u) ? simd_sum((d1.x + d1.y) + (d1.z + d1.w)) : 0.0f;
    const float v2 = (tm > 2u) ? simd_sum((d2.x + d2.y) + (d2.z + d2.w)) : 0.0f;
    const float v3 = (tm > 3u) ? simd_sum((d3.x + d3.y) + (d3.z + d3.w)) : 0.0f;
    if (lane == 0u) {
        Y[ulong(m0 + 0u) * p.N + o] = v0;
        if (tm > 1u) Y[ulong(m0 + 1u) * p.N + o] = v1;
        if (tm > 2u) Y[ulong(m0 + 2u) * p.N + o] = v2;
        if (tm > 3u) Y[ulong(m0 + 3u) * p.N + o] = v3;
    }
}

kernel void inkling_qmm_bf16_f32(
    const device uchar*    W [[buffer(0)]],
    const device float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkQmmParams& p [[buffer(3)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        if ((p.K & 3u) == 0u && k + 4u <= p.K) {
            const float4 x4 = *((const device float4*)(xr + k));
            for (uint rr = 0; rr < tn; rr++) {
                const ulong wb = (ulong)(o0 + rr) * p.K + k;
                float4 wv;
                if (FC_INK_W_F32) {
                    const uint4 u = ink_ld_w4(W + wb * 4ul, false, align_ctrl);
                    wv = float4(as_type<float>(u.x), as_type<float>(u.y), as_type<float>(u.z), as_type<float>(u.w));
                } else {
                    const uint2 u = ink_ld_w2(W + wb * 2ul, false, align_ctrl);
                    wv = float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                                as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
                }
                acc[rr] = fma(wv.x, x4.x, fma(wv.y, x4.y, fma(wv.z, x4.z, fma(wv.w, x4.w, acc[rr]))));
            }
        } else {
            const device uchar* W_raw = W + (align_ctrl & 3u);
            for (uint kk = k; kk < p.K; kk++) {
                float xv = xr[kk];
                for (uint rr = 0; rr < tn; rr++) {
                    acc[rr] = fma(ink_load_w(W_raw, (ulong)(o0 + rr) * p.K + kk), xv, acc[rr]);
                }
            }
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = do_add ? (Y[idx] + v) : v;
        }
    }
}

kernel void inkling_qmm_bf16_m8(
    const device uchar*    W [[buffer(0)]],
    const device float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkQmmParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 8u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    alignas(16) threadgroup half sA[8][36];
    alignas(16) threadgroup half sB[32][36];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_loc = tid >> 2u;        // 0..31 (n_loc)
    const uint c_blk = (tid & 3u) * 8u;  // 0, 8, 16, 24 (k_loc)
    const uint ab    = tid >> 4u;        // 0..7
    const uint ak    = (tid & 15u) * 2u; // 0..30
    const uint gm_ld = m0 + ab;
    const uint gn_ld = n0 + r_loc;
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gm_ld < p.M && (k0 + ak + 1u) < p.K) {
            const float2 xv = *(const device float2*)(X + ulong(gm_ld) * p.K + k0 + ak);
            *(threadgroup half2*)(&sA[ab][ak]) = clamp_f16x2(xv);
        } else if (gm_ld < p.M && (k0 + ak) < p.K) {
            sA[ab][ak + 0u] = clamp_f16(X[ulong(gm_ld) * p.K + k0 + ak]);
            sA[ab][ak + 1u] = half(0.0h);
        } else {
            *(threadgroup half2*)(&sA[ab][ak]) = half2(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
        if (gn_ld < p.N && (k0 + c_blk + 8u) <= p.K) {
            if (FC_INK_W_F32) {
                uint4 u0, u1;
                ink_ld_w8(W + (ulong(gn_ld) * p.K + k0 + c_blk) * 4ul, false, align_ctrl, u0, u1);
                sb_dst[0] = clamp_f16x4(float4(as_type<float>(u0.x), as_type<float>(u0.y), as_type<float>(u0.z), as_type<float>(u0.w)));
                sb_dst[1] = clamp_f16x4(float4(as_type<float>(u1.x), as_type<float>(u1.y), as_type<float>(u1.z), as_type<float>(u1.w)));
            } else {
                const uint4 u = ink_ld_w4(W + (ulong(gn_ld) * p.K + k0 + c_blk) * 2ul, false, align_ctrl);
                sb_dst[0] = clamp_f16x4(float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                                               as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u)));
                sb_dst[1] = clamp_f16x4(float4(as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u),
                                               as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u)));
            }
        } else if (gn_ld < p.N) {
            const device uchar* W_raw = W + (align_ctrl & 3u);
            const ulong wb = ulong(gn_ld) * p.K + k0 + c_blk;
            float t[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) t[i] = (k0 + c_blk + i < p.K) ? ink_load_w(W_raw, wb + i) : 0.0f;
            sb_dst[0] = clamp_f16x4(float4(t[0], t[1], t[2], t[3]));
            sb_dst[1] = clamp_f16x4(float4(t[4], t[5], t[6], t[7]));
        } else {
            sb_dst[0] = half4(0.0h);
            sb_dst[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 36);
            simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint gm  = m0 + fm;
    if (gm < p.M) {
        const uint gn = n0 + sg * 8u + fn;
        if (gn < p.N) {
            const ulong idx = ulong(gm) * p.N + gn;
            const float v0 = acc.thread_elements()[0];
            Y[idx] = do_add ? (Y[idx] + v0) : v0;
        }
        if (gn + 1u < p.N) {
            const ulong idx = ulong(gm) * p.N + gn + 1u;
            const float v1 = acc.thread_elements()[1];
            Y[idx] = do_add ? (Y[idx] + v1) : v1;
        }
    }
}

kernel void inkling_qmm_bf16_tiled(
    const device uchar*    W [[buffer(0)]],
    const device float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkQmmParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    alignas(16) threadgroup half sA[32][36];
    alignas(16) threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1u) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_loc = tid >> 2u;
    const uint c_blk = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
        if (gm_ld < p.M && (k0 + c_blk + 8u) <= p.K) {
            const device float4* xp = (const device float4*)(X + ulong(gm_ld) * p.K + k0 + c_blk);
            sa_dst[0] = clamp_f16x4(xp[0]);
            sa_dst[1] = clamp_f16x4(xp[1]);
        } else if (gm_ld < p.M) {
            const device float* xp = X + ulong(gm_ld) * p.K + k0 + c_blk;
            float t[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) t[i] = (k0 + c_blk + i < p.K) ? xp[i] : 0.0f;
            sa_dst[0] = clamp_f16x4(float4(t[0], t[1], t[2], t[3]));
            sa_dst[1] = clamp_f16x4(float4(t[4], t[5], t[6], t[7]));
        } else {
            sa_dst[0] = half4(0.0h);
            sa_dst[1] = half4(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
        if (gn_ld < p.N && (k0 + c_blk + 8u) <= p.K) {
            if (FC_INK_W_F32) {
                uint4 u0, u1;
                ink_ld_w8(W + (ulong(gn_ld) * p.K + k0 + c_blk) * 4ul, false, align_ctrl, u0, u1);
                sb_dst[0] = clamp_f16x4(float4(as_type<float>(u0.x), as_type<float>(u0.y), as_type<float>(u0.z), as_type<float>(u0.w)));
                sb_dst[1] = clamp_f16x4(float4(as_type<float>(u1.x), as_type<float>(u1.y), as_type<float>(u1.z), as_type<float>(u1.w)));
            } else {
                const uint4 u = ink_ld_w4(W + (ulong(gn_ld) * p.K + k0 + c_blk) * 2ul, false, align_ctrl);
                sb_dst[0] = clamp_f16x4(float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                                               as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u)));
                sb_dst[1] = clamp_f16x4(float4(as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u),
                                               as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u)));
            }
        } else if (gn_ld < p.N) {
            const device uchar* W_raw = W + (align_ctrl & 3u);
            const ulong wb = ulong(gn_ld) * p.K + k0 + c_blk;
            float t[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) t[i] = (k0 + c_blk + i < p.K) ? ink_load_w(W_raw, wb + i) : 0.0f;
            sb_dst[0] = clamp_f16x4(float4(t[0], t[1], t[2], t[3]));
            sb_dst[1] = clamp_f16x4(float4(t[4], t[5], t[6], t[7]));
        } else {
            sb_dst[0] = half4(0.0h);
            sb_dst[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[sg_n + 0u][kk], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8u][kk], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const uint gn = n0 + sg_n + j * 8u + fn;
                if (gn < p.N) {
                    const ulong idx = ulong(gm) * p.N + gn;
                    const float v0 = acc[i][j].thread_elements()[0];
                    Y[idx] = do_add ? (Y[idx] + v0) : v0;
                }
                if (gn + 1u < p.N) {
                    const ulong idx = ulong(gm) * p.N + gn + 1u;
                    const float v1 = acc[i][j].thread_elements()[1];
                    Y[idx] = do_add ? (Y[idx] + v1) : v1;
                }
            }
        }
    }
}

// ============================================================================
// Dynamic MLX Affine Quantization Kernels (3/4/5/6/8-bit x g32/64/128 + BF16/F16)
// Specialized via FC_INK_QS (slot 3) and FC_INK_A16 (slot 4).
// ============================================================================

kernel void inkling_f32_to_f16(
    const device float* src   [[buffer(0)]],
    device half*        dst   [[buffer(1)]],
    constant uint&      count [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid < count) dst[gid] = clamp_f16(src[gid]);
}

// Dynamic-quant embedding lookup + RMSNorm in one pass (D multiple of 4, <= 4096, TG=256).
kernel void inkling_embed_dyn_norm(
    const device uchar*    embed_w [[buffer(0)]],
    const device uchar*    embed_s [[buffer(1)]],
    const device uchar*    embed_b [[buffer(2)]],
    const device uchar*    norm_w  [[buffer(3)]],
    const device int*      ids     [[buffer(4)]],
    device float*          out     [[buffer(5)]],
    constant InkEmbedParams& p     [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint raw_tok = uint(ids[row]);
    const uint tok = (raw_tok < p.V) ? raw_tok : 0u;
    const ulong rb = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const device uchar* row_w = embed_w + ulong(tok) * rb;
    const device uchar* row_s = embed_s + ulong(tok) * sb;
    const device uchar* row_b = embed_b + ulong(tok) * sb;
    device float* dst = out + ulong(row) * p.D;

    float4 lv[4];
    float sq = 0.0f;
    uint cnt = 0u;
    const uint step = tg_size * 4u;
    for (uint k = tid * 4u; k < p.D; k += step) {
        float4 v = tfc_unpack4_codes_f4(row_w, k, FC_INK_QS);
        if (!qscheme_is_unquant(FC_INK_QS)) {
            const uint gi = qscheme_group_idx(k, FC_INK_QS);
            const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
            const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
            v = fma(v, float4(sc), float4(bi));
        }
        lv[cnt++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    threadgroup float s_sum[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (lane == 0u) s_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = tg_size >> 5u;
        const float tot = simd_sum((lane < nsg) ? s_sum[lane] : 0.0f);
        if (lane == 0u) s_sum[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_sum[0];

    cnt = 0u;
    for (uint k = tid * 4u; k < p.D; k += step) {
        const float4 v = lv[cnt++] * inv_rms;
        dst[k + 0u] = v.x * ink_load_bf16(norm_w, k + 0u);
        dst[k + 1u] = v.y * ink_load_bf16(norm_w, k + 1u);
        dst[k + 2u] = v.z * ink_load_bf16(norm_w, k + 2u);
        dst[k + 3u] = v.w * ink_load_bf16(norm_w, k + 3u);
    }
}

// Dynamic-quant GEMV (FP32 activation, FP32 output, K multiple of 16).
// When K % 32 == 0: 8 lanes/row x 32 elems = 256 elems/iter (9 exact iters for D=2304, 12 for 3072 -> 0 tail waste!).
// Grid: (ceil_div(N, 16), M, 1), TG: (32, 4, 1)
kernel void inkling_qmm_dyn_f32(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y;
    if (m0 >= p.M) return;
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);
    const device float* xr = X + ulong(m0) * p.K;
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    if ((p.K & 31u) == 0u) {
        const uint sub = lane >> 3u; // 0..3 -> row o0 + sub
        const uint hl  = lane & 7u;  // 0..7 -> k = hl * 32 + 256*i
        const uint o   = o0 + sub;
        float acc = 0.0f;
        if (o < p.N) {
            const device uchar* rw = W + ulong(o) * rb;
            const device uchar* rs = S + ulong(o) * sb;
            const device uchar* rbi = B + ulong(o) * sb;
            for (uint k = hl * 32u; k < p.K; k += 256u) {
                acc += ink_dot32_m1_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, align_ctrl,
                                           (const device float4*)(xr + k));
            }
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (hl == 0u && o < p.N) {
            const ulong idx = ulong(m0) * p.N + o;
            Y[idx] = do_add ? (Y[idx] + acc) : acc;
        }
        return;
    }

    const device uchar* W_raw = W + (align_ctrl & 3u);
    const uint tn = min(4u, p.N - o0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        float4 xv[4];
        xv[0] = *(const device float4*)(xr + k + 0u);
        xv[1] = *(const device float4*)(xr + k + 4u);
        xv[2] = *(const device float4*)(xr + k + 8u);
        xv[3] = *(const device float4*)(xr + k + 12u);
        const float4 s4 = (xv[0] + xv[1]) + (xv[2] + xv[3]);
        const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
        for (uint rr = 0u; rr < tn; ++rr) {
            const ulong row_i = ulong(o0 + rr);
            acc[rr] += tfc_dot16_scheme_f4(
                W_raw + row_i * rb, S + row_i * sb, B + row_i * sb,
                k, FC_INK_QS, FC_INK_A16, xv, xsum);
        }
    }
    for (uint rr = 0u; rr < tn; ++rr) {
        const float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            const ulong idx = ulong(m0) * p.N + (o0 + rr);
            Y[idx] = do_add ? (Y[idx] + v) : v;
        }
    }
}

// Multi-row zero-alloca streaming GEMV for small batches (M = 2..8, K multiple of 32).
// Reads W ONCE across up to 4 rows in pure scalar registers (ZERO stack allocas!).
// Grid: (ceil_div(N, 16), ceil_div(M, 4), 1), TG: (32, 4, 1)
kernel void inkling_qmm_dyn_mr4(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 4u;
    if (m0 >= p.M) return;
    const uint tm = min(4u, p.M - m0);
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    const uint sub = lane >> 3u;
    const uint hl  = lane & 7u;
    const uint o   = o0 + sub;
    if (o0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    const device float* x0 = X + ulong(m0 + 0u) * p.K;
    const device float* x1 = X + ulong(m0 + (tm > 1u ? 1u : 0u)) * p.K;
    const device float* x2 = X + ulong(m0 + (tm > 2u ? 2u : 0u)) * p.K;
    const device float* x3 = X + ulong(m0 + (tm > 3u ? 3u : 0u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (o < p.N) {
        const device uchar* rw  = W + ulong(o) * rb;
        const device uchar* rs  = S + ulong(o) * sb;
        const device uchar* rbi = B + ulong(o) * sb;
        if (tm == 4u) {
            for (uint k = hl * 32u; k < p.K; k += 256u) {
                ink_dot32_m4_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, align_ctrl, 4u,
                                    (const device float4*)(x0 + k), (const device float4*)(x1 + k),
                                    (const device float4*)(x2 + k), (const device float4*)(x3 + k),
                                    a0, a1, a2, a3);
            }
        } else {
            for (uint k = hl * 32u; k < p.K; k += 256u) {
                ink_dot32_m4_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, align_ctrl, tm,
                                    (const device float4*)(x0 + k), (const device float4*)(x1 + k),
                                    (const device float4*)(x2 + k), (const device float4*)(x3 + k),
                                    a0, a1, a2, a3);
            }
        }
    }
    a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);
    if (tm > 1u) { a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u); }
    if (tm > 2u) { a2 += simd_shuffle_xor(a2, 4u); a2 += simd_shuffle_xor(a2, 2u); a2 += simd_shuffle_xor(a2, 1u); }
    if (tm > 3u) { a3 += simd_shuffle_xor(a3, 4u); a3 += simd_shuffle_xor(a3, 2u); a3 += simd_shuffle_xor(a3, 1u); }
    if (hl == 0u && o < p.N) {
        const ulong i0 = ulong(m0 + 0u) * p.N + o; Y[i0] = do_add ? (Y[i0] + a0) : a0;
        if (tm > 1u) { const ulong i1 = ulong(m0 + 1u) * p.N + o; Y[i1] = do_add ? (Y[i1] + a1) : a1; }
        if (tm > 2u) { const ulong i2 = ulong(m0 + 2u) * p.N + o; Y[i2] = do_add ? (Y[i2] + a2) : a2; }
        if (tm > 3u) { const ulong i3 = ulong(m0 + 3u) * p.N + o; Y[i3] = do_add ? (Y[i3] + a3) : a3; }
    }
}

struct InkArgmaxOut { uint idx; float val; };
struct InkArgmaxParams {
    uint  M;       // 1..4
    uint  N;       // vocab_size
    uint  K;       // D (multiple of 32)
    float softcap; // 0 = no softcap
    uint  align_ctrl;
};

// Zero-alloca fused dynamic LM-head + optional softcap + partial argmax for M in [1..4].
// Grid: (n_tg <= 1024, 1, 1), TG: (32, 4, 1). Outputs parts[M * n_tg] compatible with common::argmax_stage2.
kernel void inkling_qmm_dyn_argmax(
    const device uchar*       W     [[buffer(0)]],
    const device uchar*       S     [[buffer(1)]],
    const device uchar*       B     [[buffer(2)]],
    const device float*       X     [[buffer(3)]],
    device InkArgmaxOut*      parts [[buffer(4)]],
    constant InkArgmaxParams& p     [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 n_tg                      [[threadgroups_per_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint tm  = min(4u, p.M);
    const uint sub = lane >> 3u;
    const uint hl  = lane & 7u;
    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    const device float* x0 = X;
    const device float* x1 = X + ulong(tm > 1u ? 1u : 0u) * p.K;
    const device float* x2 = X + ulong(tm > 2u ? 2u : 0u) * p.K;
    const device float* x3 = X + ulong(tm > 3u ? 3u : 0u) * p.K;

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint  bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;

    const uint stride = n_tg.x * 16u;
    for (uint o_base = (tgid.x * 4u + sg) * 4u; o_base < p.N; o_base += stride) {
        const uint o = o_base + sub;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (o < p.N) {
            const device uchar* rw  = W + ulong(o) * rb;
            const device uchar* rs  = S + ulong(o) * sb;
            const device uchar* rbi = B + ulong(o) * sb;
            if (tm == 1u) {
                for (uint k = hl * 32u; k < p.K; k += 256u) {
                    a0 += ink_dot32_m1_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, p.align_ctrl,
                                              (const device float4*)(x0 + k));
                }
            } else if (tm == 4u) {
                for (uint k = hl * 32u; k < p.K; k += 256u) {
                    ink_dot32_m4_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, p.align_ctrl, 4u,
                                        (const device float4*)(x0 + k), (const device float4*)(x1 + k),
                                        (const device float4*)(x2 + k), (const device float4*)(x3 + k),
                                        a0, a1, a2, a3);
                }
            } else {
                for (uint k = hl * 32u; k < p.K; k += 256u) {
                    ink_dot32_m4_stream(rw, rs, rbi, k, FC_INK_QS, FC_INK_A16, p.align_ctrl, tm,
                                        (const device float4*)(x0 + k), (const device float4*)(x1 + k),
                                        (const device float4*)(x2 + k), (const device float4*)(x3 + k),
                                        a0, a1, a2, a3);
                }
            }
        }
        #define INK_UPD_MAX(A, BV, BI) do { \
            float _v = (A); \
            _v += simd_shuffle_xor(_v, 4u); _v += simd_shuffle_xor(_v, 2u); _v += simd_shuffle_xor(_v, 1u); \
            if (hl == 0u && o < p.N) { \
                if (p.softcap > 0.0f) _v = p.softcap * safe_tanh(_v / p.softcap); \
                if (is_finite_f32(_v) && (_v > (BV) || (_v == (BV) && o < (BI)))) { (BV) = _v; (BI) = o; } \
            } \
        } while (0)
        INK_UPD_MAX(a0, bv0, bi0);
        if (tm > 1u) INK_UPD_MAX(a1, bv1, bi1);
        if (tm > 2u) INK_UPD_MAX(a2, bv2, bi2);
        if (tm > 3u) INK_UPD_MAX(a3, bv3, bi3);
        #undef INK_UPD_MAX
    }

    threadgroup float sv[4][4];
    threadgroup uint  si[4][4];
    #define INK_RED_SG(M_IDX, BV, BI) do { \
        float _bv = (BV); uint _bi = (BI); \
        float _ov = simd_shuffle_xor(_bv, 8u); uint _oi = simd_shuffle_xor(_bi, 8u); \
        if (is_finite_f32(_ov) && (_ov > _bv || (_ov == _bv && _oi < _bi))) { _bv = _ov; _bi = _oi; } \
        _ov = simd_shuffle_xor(_bv, 16u); _oi = simd_shuffle_xor(_bi, 16u); \
        if (is_finite_f32(_ov) && (_ov > _bv || (_ov == _bv && _oi < _bi))) { _bv = _ov; _bi = _oi; } \
        if (lane == 0u) { sv[(M_IDX)][sg] = _bv; si[(M_IDX)][sg] = _bi; } \
    } while (0)
    INK_RED_SG(0u, bv0, bi0);
    if (tm > 1u) INK_RED_SG(1u, bv1, bi1);
    if (tm > 2u) INK_RED_SG(2u, bv2, bi2);
    if (tm > 3u) INK_RED_SG(3u, bv3, bi3);
    #undef INK_RED_SG

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        for (uint m = 0u; m < tm; ++m) {
            float bv = -INFINITY;
            uint  bi = 0u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const float v = sv[m][s];
                const uint  i = si[m][s];
                if (is_finite_f32(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
            }
            parts[ulong(m) * n_tg.x + tgid.x] = InkArgmaxOut{bi, bv};
        }
    }
}

__attribute__((always_inline)) inline void ink_zero_h4x8(threadgroup half4* d) {
    d[0] = half4(0.0h); d[1] = half4(0.0h); d[2] = half4(0.0h); d[3] = half4(0.0h);
    d[4] = half4(0.0h); d[5] = half4(0.0h); d[6] = half4(0.0h); d[7] = half4(0.0h);
}

// 128-byte cache-line coalesced 4-SG Split-K MMA small-batch dense linear (M = 2..8, BM=8, BN=16, BK=128, 6 KiB TG mem!).
// 8 consecutive lanes load 1 FULL 128-byte cache line per Q8 row (0% DRAM overfetch!), 4x fewer K-iters/barriers,
// 144 TGs for wo_ud (3.6 TGs/core!), and 4 SGs split BK=128 (4 regs/thread, 2 KiB sOut aliases sA+sB!).
// Grid: (ceil_div(N, 16), ceil_div(M, 8), 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_m8_fast(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 8u;
    const uint n0 = tgid.x * 16u;
    if (m0 >= p.M || n0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    // 6 KiB union: sA[8][128] (2 KiB) + sB[16][128] (4 KiB), reused as sOut[4][8][16] FP32 (2 KiB) at epilogue!
    alignas(16) threadgroup uint4 sMem[384];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 8u * 128u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_r   = tid >> 4u;         // 0..7 (8 rows)
    const uint a_c   = (tid & 15u) * 8u;  // 0, 8, ..., 120 (16 threads/row x 8 floats = 128!)
    const bool gm_ok = (m0 + a_r < p.M);
    const device float* x_row = X + ulong(gm_ok ? (m0 + a_r) : 0u) * p.K + a_c;

    const uint r_loc = tid >> 3u;         // 0..15 (16 rows)
    const uint c_blk = (tid & 7u) * 16u;  // 0, 16, ..., 112 (8 consecutive lanes = 128-byte FULL cache line!)
    const uint gn_ld = n0 + r_loc;
    const bool gn_ok = (gn_ld < p.N);
    const ulong w_ri = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* w_row = W + w_ri * rb;
    const device uchar* s_row = S + w_ri * sb;
    const device uchar* b_row = B + w_ri * sb;

    const uint sg_k       = sg * 32u;     // Each SG handles 32 of the 128 K elements!
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    #define INK_M8K128_MMA() do { \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a, b0, b1; \
            simdgroup_load(a,  sA + sg_k + kk, 128); \
            simdgroup_load(b0, sB + 0u * 128u + sg_k + kk, 128, ulong2(0, 0), true); \
            simdgroup_load(b1, sB + 8u * 128u + sg_k + kk, 128, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(acc0, a, b0, acc0); \
            simdgroup_multiply_accumulate(acc1, a, b1, acc1); \
        } \
    } while (0)

    const uint bc = qscheme_bits_code(FC_INK_QS);
    if (bc == QSCHEME_BITS_Q8) {
        half4 xa0 = half4(0.0h), xa1 = half4(0.0h);
        if (gm_ok && a_c < p.K) { const device float4* xp = (const device float4*)x_row; xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]); }
        const bool w_ok0 = gn_ok && (c_blk < p.K);
        uint4 wq = w_ok0 ? ink_ld_w4(w_row + ulong(c_blk), FC_INK_A16, align_ctrl) : uint4(0u);
        const uint gi0 = qscheme_group_idx(c_blk, FC_INK_QS);
        float sc = w_ok0 ? tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi0) * 2ul)) : 0.0f;
        float bi = w_ok0 ? tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi0) * 2ul)) : 0.0f;
        {
            threadgroup half4* sa = (threadgroup half4*)(sA + a_r * 128u + a_c);
            sa[0] = xa0; sa[1] = xa1;
            threadgroup half4* sb_d = (threadgroup half4*)(sB + r_loc * 128u + c_blk);
            const float4 sc4 = float4(sc), bi4 = float4(bi);
            sb_d[0] = w_ok0 ? half4(fma(float4(as_type<uchar4>(wq.x)), sc4, bi4)) : half4(0.0h);
            sb_d[1] = w_ok0 ? half4(fma(float4(as_type<uchar4>(wq.y)), sc4, bi4)) : half4(0.0h);
            sb_d[2] = w_ok0 ? half4(fma(float4(as_type<uchar4>(wq.z)), sc4, bi4)) : half4(0.0h);
            sb_d[3] = w_ok0 ? half4(fma(float4(as_type<uchar4>(wq.w)), sc4, bi4)) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
            const uint kn = k0 + 128u;
            const bool has_nxt = (kn < p.K);
            bool w_ok = false;
            if (has_nxt) {
                if (gm_ok && (kn + a_c < p.K)) {
                    const device float4* xp = (const device float4*)(x_row + kn);
                    xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]);
                } else { xa0 = half4(0.0h); xa1 = half4(0.0h); }
                w_ok = gn_ok && (kn + c_blk < p.K);
                if (w_ok) {
                    wq = ink_ld_w4(w_row + ulong(kn + c_blk), FC_INK_A16, align_ctrl);
                    const uint gi = qscheme_group_idx(kn + c_blk, FC_INK_QS);
                    sc = tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi) * 2ul));
                    bi = tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi) * 2ul));
                }
            }
            INK_M8K128_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup half4* sa = (threadgroup half4*)(sA + a_r * 128u + a_c);
                sa[0] = xa0; sa[1] = xa1;
                threadgroup half4* sb_d = (threadgroup half4*)(sB + r_loc * 128u + c_blk);
                const float4 sc4 = float4(sc), bi4 = float4(bi);
                sb_d[0] = w_ok ? half4(fma(float4(as_type<uchar4>(wq.x)), sc4, bi4)) : half4(0.0h);
                sb_d[1] = w_ok ? half4(fma(float4(as_type<uchar4>(wq.y)), sc4, bi4)) : half4(0.0h);
                sb_d[2] = w_ok ? half4(fma(float4(as_type<uchar4>(wq.z)), sc4, bi4)) : half4(0.0h);
                sb_d[3] = w_ok ? half4(fma(float4(as_type<uchar4>(wq.w)), sc4, bi4)) : half4(0.0h);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q6) {
        half4 xa0 = half4(0.0h), xa1 = half4(0.0h);
        if (gm_ok && a_c < p.K) { const device float4* xp = (const device float4*)x_row; xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]); }
        const bool w_ok0 = gn_ok && (c_blk < p.K);
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        half2 sc2 = half2(0.0h), bi2 = half2(0.0h);
        if (w_ok0) {
            ink_ld_w3(w_row + ((ulong(c_blk) * 6ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
            const uint gi0 = qscheme_group_idx(c_blk, FC_INK_QS);
            sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi0) * 2ul))));
            bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi0) * 2ul))));
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(sA + a_r * 128u + a_c);
            sa[0] = xa0; sa[1] = xa1;
            threadgroup half4* sb_d = (threadgroup half4*)(sB + r_loc * 128u + c_blk);
            if (w_ok0) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
            else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
            const uint kn = k0 + 128u;
            const bool has_nxt = (kn < p.K);
            bool w_ok = false;
            if (has_nxt) {
                if (gm_ok && (kn + a_c < p.K)) {
                    const device float4* xp = (const device float4*)(x_row + kn);
                    xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]);
                } else { xa0 = half4(0.0h); xa1 = half4(0.0h); }
                w_ok = gn_ok && (kn + c_blk < p.K);
                if (w_ok) {
                    ink_ld_w3(w_row + ((ulong(kn + c_blk) * 6ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
                    const uint gi = qscheme_group_idx(kn + c_blk, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi) * 2ul))));
                }
            }
            INK_M8K128_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup half4* sa = (threadgroup half4*)(sA + a_r * 128u + a_c);
                sa[0] = xa0; sa[1] = xa1;
                threadgroup half4* sb_d = (threadgroup half4*)(sB + r_loc * 128u + c_blk);
                if (w_ok) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
                else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // General fallback (Q3, Q4, Q5, BF16, F16): tid < 64 loads 16 rows x 4 blocks of 32 elems = 128!
        const uint br32 = tid >> 2u;         // 0..15 for tid < 64
        const uint bc32 = (tid & 3u) * 32u;  // 0, 32, 64, 96
        const uint gn32 = n0 + br32;
        const bool gn32_ok = (tid < 64u) && (gn32 < p.N);
        const ulong ri32 = ulong(gn32_ok ? gn32 : 0u);
        const device uchar* rw32 = W + ri32 * rb;
        const device uchar* rs32 = S + ri32 * sb;
        const device uchar* rb32 = B + ri32 * sb;
        for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* sa = (threadgroup half4*)(sA + a_r * 128u + a_c);
            if (gm_ok && (k0 + a_c < p.K)) {
                const device float4* xp = (const device float4*)(x_row + k0);
                sa[0] = clamp_f16x4(xp[0]); sa[1] = clamp_f16x4(xp[1]);
            } else { sa[0] = half4(0.0h); sa[1] = half4(0.0h); }
            if (tid < 64u) {
                threadgroup half4* sb_d = (threadgroup half4*)(sB + br32 * 128u + bc32);
                if (gn32_ok && (k0 + bc32 < p.K)) {
                    ink_dequant32_to_tg(rw32, rs32, rb32, k0 + bc32, FC_INK_QS, FC_INK_A16, align_ctrl, sb_d);
                } else ink_zero_h4x8(sb_d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            INK_M8K128_MMA();
        }
    }
    #undef INK_M8K128_MMA

    // Reduce the 4 split-K simdgroup tiles inside the reused sMem buffer (zero extra TG memory!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sOut = (threadgroup float*)sMem; // [4][8][16] = 512 floats = 2 KiB!
    simdgroup_store(acc0, sOut + sg * 128u + 0u, 16);
    simdgroup_store(acc1, sOut + sg * 128u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 128 threads write 1 element of the [8, 16] output tile!
    const uint om = tid >> 4u;  // 0..7
    const uint on = tid & 15u;  // 0..15
    const uint gm = m0 + om;
    const uint gn = n0 + on;
    if (gm < p.M && gn < p.N) {
        const float v = (sOut[0u * 128u + tid] + sOut[1u * 128u + tid])
                      + (sOut[2u * 128u + tid] + sOut[3u * 128u + tid]);
        const ulong idx = ulong(gm) * p.N + gn;
        Y[idx] = do_add ? (Y[idx] + v) : v;
    }
}

// High-occupancy MMA fused LM-head + softcap + argmax for M in [2..4] (BM=8, BN=64, BK=32, 4.5 KiB TG mem!).
// Direct-register row argmax reduction via simd_shuffle_xor(1, 8) (ZERO sOut!), runs at full Q6 DRAM BW!
// Grid: (n_tg <= 1024, 1, 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_m8_argmax(
    const device uchar*       W     [[buffer(0)]],
    const device uchar*       S     [[buffer(1)]],
    const device uchar*       B     [[buffer(2)]],
    const device float*       X     [[buffer(3)]],
    device InkArgmaxOut*      parts [[buffer(4)]],
    constant InkArgmaxParams& p     [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 n_tg                      [[threadgroups_per_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint tm  = min(4u, p.M);
    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    alignas(16) threadgroup half sA[8][32];  //   512 B
    alignas(16) threadgroup half sB[64][32]; // 4,096 B

    const uint a_r   = tid >> 2u;
    const uint a_c   = (tid & 3u) * 8u;
    const bool a_act = (tid < 32u);
    const bool gm_ok = a_act && (a_r < tm);
    const device float* x_row = X + ulong(gm_ok ? a_r : 0u) * p.K + a_c;

    const uint r_loc = tid >> 1u;
    const uint c_blk = (tid & 1u) * 16u;
    const uint sg_n  = sg * 16u;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float bv = -INFINITY;
    uint  bi = 0u;
    const uint bc = qscheme_bits_code(FC_INK_QS);
    const uint stride = n_tg.x * 64u;

    #define INK_M8A_MMA() do { \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a, b0, b1; \
            simdgroup_load(a,  &sA[0][kk], 32); \
            simdgroup_load(b0, &sB[sg_n + 0u][kk], 32, ulong2(0, 0), true); \
            simdgroup_load(b1, &sB[sg_n + 8u][kk], 32, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(acc0, a, b0, acc0); \
            simdgroup_multiply_accumulate(acc1, a, b1, acc1); \
        } \
    } while (0)

    for (uint n0 = tgid.x * 64u; n0 < p.N; n0 += stride) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint gn_ld = n0 + r_loc;
        const bool gn_ok = (gn_ld < p.N);
        const ulong w_ri = ulong(gn_ok ? gn_ld : 0u);
        const device uchar* w_row = W + w_ri * rb;
        const device uchar* s_row = S + w_ri * sb;
        const device uchar* b_row = B + w_ri * sb;

        if (bc == QSCHEME_BITS_Q6) {
            half4 xa0 = half4(0.0h), xa1 = half4(0.0h);
            if (gm_ok) { const device float4* xp = (const device float4*)x_row; xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]); }
            uint w0 = 0u, w1 = 0u, w2 = 0u;
            half2 sc2 = half2(0.0h), bi2 = half2(0.0h);
            if (gn_ok) {
                ink_ld_w3(w_row + ((ulong(c_blk) * 6ul) >> 3u), FC_INK_A16, p.align_ctrl, w0, w1, w2);
                sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row))));
                bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row))));
            }
            if (a_act) { threadgroup half4* sa = (threadgroup half4*)(&sA[a_r][a_c]); sa[0] = xa0; sa[1] = xa1; }
            {
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
                if (gn_ok) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
                else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
                const uint kn = k0 + 32u;
                const bool has_nxt = (kn < p.K);
                if (has_nxt) {
                    if (gm_ok) { const device float4* xp = (const device float4*)(x_row + kn); xa0 = clamp_f16x4(xp[0]); xa1 = clamp_f16x4(xp[1]); }
                    if (gn_ok) {
                        ink_ld_w3(w_row + ((ulong(kn + c_blk) * 6ul) >> 3u), FC_INK_A16, p.align_ctrl, w0, w1, w2);
                        const uint gi = qscheme_group_idx(kn + c_blk, FC_INK_QS);
                        sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi) * 2ul))));
                        bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi) * 2ul))));
                    }
                }
                INK_M8A_MMA();
                if (has_nxt) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (a_act) { threadgroup half4* sa = (threadgroup half4*)(&sA[a_r][a_c]); sa[0] = xa0; sa[1] = xa1; }
                    threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
                    if (gn_ok) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
                    else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            const uint gn32 = n0 + tid;
            const bool gn32_ok = (tid < 64u) && (gn32 < p.N);
            const ulong ri32 = ulong(gn32_ok ? gn32 : 0u);
            const device uchar* rw32 = W + ri32 * rb;
            const device uchar* rs32 = S + ri32 * sb;
            const device uchar* rb32 = B + ri32 * sb;
            for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
                if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (a_act) {
                    threadgroup half4* sa = (threadgroup half4*)(&sA[a_r][a_c]);
                    if (gm_ok) { const device float4* xp = (const device float4*)(x_row + k0); sa[0] = clamp_f16x4(xp[0]); sa[1] = clamp_f16x4(xp[1]); }
                    else { sa[0] = half4(0.0h); sa[1] = half4(0.0h); }
                }
                if (tid < 64u) {
                    threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                    if (gn32_ok) ink_dequant32_to_tg(rw32, rs32, rb32, k0, FC_INK_QS, FC_INK_A16, p.align_ctrl, sb_d);
                    else ink_zero_h4x8(sb_d);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                INK_M8A_MMA();
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (fm < tm) {
            const uint gn0 = n0 + sg_n + fn;
            const uint gn1 = gn0 + 8u;
            #define INK_M8A_CAND(VAL, COL) do { \
                const uint _c = (COL); \
                if (_c < p.N) { \
                    float _v = (VAL); \
                    if (p.softcap > 0.0f) _v = p.softcap * safe_tanh(_v / p.softcap); \
                    if (is_finite_f32(_v) && (_v > bv || (_v == bv && _c < bi))) { bv = _v; bi = _c; } \
                } \
            } while (0)
            INK_M8A_CAND(acc0.thread_elements()[0], gn0 + 0u);
            INK_M8A_CAND(acc0.thread_elements()[1], gn0 + 1u);
            INK_M8A_CAND(acc1.thread_elements()[0], gn1 + 0u);
            INK_M8A_CAND(acc1.thread_elements()[1], gn1 + 1u);
            #undef INK_M8A_CAND
        }
    }
    #undef INK_M8A_MMA

    // Reduce the 4 lanes sharing row `fm` (differing only in lane bit 0 and bit 3 -> xor 1, xor 8!)
    float ov = simd_shuffle_xor(bv, 1u); uint oi = simd_shuffle_xor(bi, 1u);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    ov = simd_shuffle_xor(bv, 8u); oi = simd_shuffle_xor(bi, 8u);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }

    threadgroup float sv[4][4];
    threadgroup uint  si[4][4];
    if (fn == 0u && fm < tm) {
        sv[fm][sg] = bv;
        si[fm][sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < tm) {
        float mbv = -INFINITY;
        uint  mbi = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[lane][s];
            const uint  i = si[lane][s];
            if (is_finite_f32(v) && (v > mbv || (v == mbv && i < mbi))) { mbv = v; mbi = i; }
        }
        parts[ulong(lane) * n_tg.x + tgid.x] = InkArgmaxOut{mbi, mbv};
    }
}

// Software-pipelined Metal 3.0 FP16-X dynamic tiled prefill (BM=64, BN=64, BK=32, 8 KiB TG mem = 4 TGs/core!).
// Overlaps global loads of the next k0+32 tile with the 64x64x32 MMA; zero allocas; 2D L2 swizzle.
// Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_tiled64_f16x(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device half*     X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint2 n_tg               [[threadgroups_per_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    alignas(16) threadgroup half sA[64][32]; // 4,096 B
    alignas(16) threadgroup half sB[64][32]; // 4,096 B -> 8 KiB total = 4 TGs/core!

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_loc = tid >> 1u;        // 0..63
    const uint h_idx = tid & 1u;         // 0 or 1
    const uint c_blk = h_idx * 16u;      // 0 or 16
    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = (gm_ld < p.M);
    const bool gn_ok = (gn_ld < p.N);
    const device half* x_row  = X + ulong(gm_ok ? gm_ld : 0u) * p.K + c_blk;
    const ulong w_ri = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* w_row = W + w_ri * rb;
    const device uchar* s_row = S + w_ri * sb;
    const device uchar* b_row = B + w_ri * sb;

    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    #define INK_T64_MMA() do { \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            _Pragma("clang loop unroll(full)") \
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[sg_m + i * 8u][kk], 32); \
            _Pragma("clang loop unroll(full)") \
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg_n + j * 8u][kk], 32, ulong2(0, 0), true); \
            _Pragma("clang loop unroll(full)") \
            for (uint i = 0u; i < 4u; ++i) \
                _Pragma("clang loop unroll(full)") \
                for (uint j = 0u; j < 4u; ++j) \
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } while (0)

    const uint bc = qscheme_bits_code(FC_INK_QS);
    if (bc == QSCHEME_BITS_Q8) {
        // Software-pipelined Q8 path (all Inkling-2 attention projections!): prefetch next tile during MMA!
        uint4 xa0 = uint4(0u), xa1 = uint4(0u);
        if (gm_ok) { const device uint4* xp = (const device uint4*)x_row; xa0 = xp[0]; xa1 = xp[1]; }
        uint4 wq = gn_ok ? ink_ld_w4(w_row + ulong(c_blk), FC_INK_A16, align_ctrl) : uint4(0u);
        float sc = gn_ok ? tfc_bf16f(tfc_ld_u16_b(s_row)) : 0.0f;
        float bi = gn_ok ? tfc_bf16f(tfc_ld_u16_b(b_row)) : 0.0f;
        {
            threadgroup uint4* sa = (threadgroup uint4*)(&sA[r_loc][c_blk]);
            sa[0] = xa0; sa[1] = xa1;
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
            const float4 sc4 = float4(sc), bi4 = float4(bi);
            sb_d[0] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.x)), sc4, bi4)) : half4(0.0h);
            sb_d[1] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.y)), sc4, bi4)) : half4(0.0h);
            sb_d[2] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.z)), sc4, bi4)) : half4(0.0h);
            sb_d[3] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.w)), sc4, bi4)) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.K);
            if (has_nxt) {
                if (gm_ok) { const device uint4* xp = (const device uint4*)(x_row + kn); xa0 = xp[0]; xa1 = xp[1]; }
                if (gn_ok) {
                    wq = ink_ld_w4(w_row + ulong(kn + c_blk), FC_INK_A16, align_ctrl);
                    const uint gi = qscheme_group_idx(kn + c_blk, FC_INK_QS);
                    sc = tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi) * 2ul));
                    bi = tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi) * 2ul));
                }
            }
            INK_T64_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup uint4* sa = (threadgroup uint4*)(&sA[r_loc][c_blk]);
                sa[0] = xa0; sa[1] = xa1;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
                const float4 sc4 = float4(sc), bi4 = float4(bi);
                sb_d[0] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.x)), sc4, bi4)) : half4(0.0h);
                sb_d[1] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.y)), sc4, bi4)) : half4(0.0h);
                sb_d[2] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.z)), sc4, bi4)) : half4(0.0h);
                sb_d[3] = gn_ok ? half4(fma(float4(as_type<uchar4>(wq.w)), sc4, bi4)) : half4(0.0h);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q6) {
        uint4 xa0 = uint4(0u), xa1 = uint4(0u);
        if (gm_ok) { const device uint4* xp = (const device uint4*)x_row; xa0 = xp[0]; xa1 = xp[1]; }
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        half2 sc2 = half2(0.0h), bi2 = half2(0.0h);
        if (gn_ok) {
            ink_ld_w3(w_row + ((ulong(c_blk) * 6ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
            sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row))));
            bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row))));
        }
        {
            threadgroup uint4* sa = (threadgroup uint4*)(&sA[r_loc][c_blk]);
            sa[0] = xa0; sa[1] = xa1;
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
            if (gn_ok) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
            else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.K);
            if (has_nxt) {
                if (gm_ok) { const device uint4* xp = (const device uint4*)(x_row + kn); xa0 = xp[0]; xa1 = xp[1]; }
                if (gn_ok) {
                    ink_ld_w3(w_row + ((ulong(kn + c_blk) * 6ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
                    const uint gi = qscheme_group_idx(kn + c_blk, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(s_row + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(b_row + ulong(gi) * 2ul))));
                }
            }
            INK_T64_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup uint4* sa = (threadgroup uint4*)(&sA[r_loc][c_blk]);
                sa[0] = xa0; sa[1] = xa1;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[r_loc][c_blk]);
                if (gn_ok) ink_dequant16_q6_h2(w0, w1, w2, sc2, bi2, sb_d);
                else { sb_d[0] = half4(0.0h); sb_d[1] = half4(0.0h); sb_d[2] = half4(0.0h); sb_d[3] = half4(0.0h); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // General fallback (Q3, Q4, Q5, BF16, F16): tid < 64 loads 32 elems/row via ink_dequant32_to_tg!
        const uint br32 = tid; // 0..63 for tid < 64
        const uint gn32 = n0 + br32;
        const bool gn32_ok = (gn32 < p.N);
        const ulong ri32 = ulong(gn32_ok ? gn32 : 0u);
        const device uchar* rw32 = W + ri32 * rb;
        const device uchar* rs32 = S + ri32 * sb;
        const device uchar* rb32 = B + ri32 * sb;
        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint4* sa = (threadgroup uint4*)(&sA[r_loc][c_blk]);
            if (gm_ok) { const device uint4* xp = (const device uint4*)(x_row + k0); sa[0] = xp[0]; sa[1] = xp[1]; }
            else       { sa[0] = uint4(0u); sa[1] = uint4(0u); }
            if (tid < 64u) {
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[br32][0]);
                if (gn32_ok) ink_dequant32_to_tg(rw32, rs32, rb32, k0, FC_INK_QS, FC_INK_A16, align_ctrl, sb_d);
                else ink_zero_h4x8(sb_d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            INK_T64_MMA();
        }
    }
    #undef INK_T64_MMA

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * p.N;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint gn = n0 + sg_n + j * 8u + fn;
                const float v0 = acc[i][j].thread_elements()[0];
                const float v1 = acc[i][j].thread_elements()[1];
                if (gn + 1u < p.N) {
                    if (do_add) {
                        const float2 cur = *(const device float2*)(yr + gn);
                        *(device float2*)(yr + gn) = cur + float2(v0, v1);
                    } else {
                        *(device float2*)(yr + gn) = float2(v0, v1);
                    }
                } else if (gn < p.N) {
                    yr[gn] = do_add ? (yr[gn] + v0) : v0;
                }
            }
        }
    }
}

// High-throughput Metal 3.0 dynamic-quant tiled prefill MMA (BM=64, BN=64, BK=64, 16 KiB TG mem).
// ALL 128 threads load sA (float4 x 8) and dequantize sB (ink_dequant32_to_tg). 2D L2 tile swizzle.
// Direct register writeback (zero sOut).
// Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_tiled64(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint2 n_tg               [[threadgroups_per_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  lane               [[thread_index_in_simdgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    alignas(16) threadgroup half sA[64][64]; // 8,192 B
    alignas(16) threadgroup half sB[64][64]; // 8,192 B

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_loc = tid >> 1u;     // 0..63
    const uint c_blk = (tid & 1u) * 32u; // 0 or 32
    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = (gm_ld < p.M);
    const bool gn_ok = (gn_ld < p.N);
    const device float* x_row = X + ulong(gm_ok ? gm_ld : 0u) * p.K;
    const ulong w_ri = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* w_row = W + w_ri * rb;
    const device uchar* s_row = S + w_ri * sb;
    const device uchar* b_row = B + w_ri * sb;

    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kb = k0 + c_blk;

        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
        if (gm_ok && kb < p.K) {
            const device float4* xp = (const device float4*)(x_row + kb);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sa_dst[i] = clamp_f16x4(xp[i]);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sa_dst[i] = half4(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
        if (gn_ok && kb < p.K) {
            ink_dequant32_to_tg(w_row, s_row, b_row, kb, FC_INK_QS, FC_INK_A16, align_ctrl, sb_dst);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[4], bm[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + i * 8u][kk], 64);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg_n + j * 8u][kk], 64, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * p.N;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint gn = n0 + sg_n + j * 8u + fn;
                const float v0 = acc[i][j].thread_elements()[0];
                const float v1 = acc[i][j].thread_elements()[1];
                if (gn + 1u < p.N) {
                    if (do_add) {
                        const float2 cur = *(const device float2*)(yr + gn);
                        *(device float2*)(yr + gn) = cur + float2(v0, v1);
                    } else {
                        *(device float2*)(yr + gn) = float2(v0, v1);
                    }
                } else if (gn < p.N) {
                    yr[gn] = do_add ? (yr[gn] + v0) : v0;
                }
            }
        }
    }
}

// Dynamic-quant small-batch MMA (BM=8, BN=32, BK=32, K multiple of 32).
// Grid: (ceil_div(N, 32), ceil_div(M, 8), 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_m8(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 8u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    alignas(16) threadgroup half  sA[8][36];
    alignas(16) threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ab = tid >> 4u;        // 0..7
    const uint ak = (tid & 15u) * 2u; // 0..30
    const uint br = tid >> 1u;        // 0..31 for tid < 64
    const uint bh = tid & 1u;         // 0 or 1 (16-elem half)
    const uint gm_ld = m0 + ab;
    const uint gn_ld = n0 + br;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_ld < p.M) {
            const device float* xp = X + ulong(gm_ld) * p.K + k0 + ak;
            sA[ab][ak + 0u] = (k0 + ak + 0u < p.K) ? clamp_f16(xp[0]) : half(0.0h);
            sA[ab][ak + 1u] = (k0 + ak + 1u < p.K) ? clamp_f16(xp[1]) : half(0.0h);
        } else {
            sA[ab][ak + 0u] = half(0.0h);
            sA[ab][ak + 1u] = half(0.0h);
        }

        if (tid < 64u) {
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);
            if (gn_ld < p.N && (k0 + bh * 16u) < p.K) {
                const ulong ri = ulong(gn_ld);
                ink_dequant16_to_tg(W + ri * rb, S + ri * sb, B + ri * sb,
                                    k0 + bh * 16u, FC_INK_QS, FC_INK_A16, sb_dst);
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h);
                sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 36);
            simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_ld < p.M) {
        const uint gn0 = n0 + ak;
        if (gn0 < p.N) {
            const ulong idx = ulong(gm_ld) * p.N + gn0;
            const float v = sOut[ab][ak];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            const ulong idx = ulong(gm_ld) * p.N + gn0 + 1u;
            const float v = sOut[ab][ak + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// Dynamic-quant tiled prefill MMA (BM=32, BN=32, BK=32, K multiple of 32).
// Grid: (ceil_div(N, 32), ceil_div(M, 32), 1), TG: (128, 1, 1)
kernel void inkling_qmm_dyn_tiled(
    const device uchar*    W [[buffer(0)]],
    const device uchar*    S [[buffer(1)]],
    const device uchar*    B [[buffer(2)]],
    const device float*    X [[buffer(3)]],
    device float*          Y [[buffer(4)]],
    constant InkQmmParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  sg                 [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    const ulong rb = qscheme_row_bytes(p.K, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_INK_QS);

    alignas(16) threadgroup half sA[32][36];
    alignas(16) threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1u) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_loc = tid >> 2u;
    const uint c_blk = (tid & 3u) * 8u;
    const uint br    = tid >> 1u;
    const uint bh    = tid & 1u;
    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + br;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_ld < p.M) {
            const device float* xp = X + ulong(gm_ld) * p.K + k0 + c_blk;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                sA[r_loc][c_blk + i] = (k0 + c_blk + i < p.K) ? clamp_f16(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sA[r_loc][c_blk + i] = half(0.0h);
        }

        if (tid < 64u) {
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);
            if (gn_ld < p.N && (k0 + bh * 16u) < p.K) {
                const ulong ri = ulong(gn_ld);
                ink_dequant16_to_tg(W + ri * rb, S + ri * sb, B + ri * sb,
                                    k0 + bh * 16u, FC_INK_QS, FC_INK_A16, sb_dst);
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h);
                sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[sg_n + 0u][kk], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8u][kk], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][32];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_ld < p.M) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint gn = n0 + c_blk + i;
            if (gn < p.N) {
                const ulong idx = ulong(gm_ld) * p.N + gn;
                const float v = sOut[r_loc][c_blk + i];
                Y[idx] = p.add_residual ? (Y[idx] + v) : v;
            }
        }
    }
}

// Dynamic-quant MoE W13 (interleaved 2*I rows: 2j=gate, 2j+1=up) + softcapped SwiGLU, decode (M < 4).
// Zero-alloca streaming Q3 paired path; 8 lanes/unit x 32 elems = 256 elems/iter (9 exact iters for D=2304!).
// Grid: (ceil_div(I, 16), M * K_top, 1), TG: (32, 4, 1)
kernel void inkling_moe_w13_dyn(
    const device uchar*    w13_w   [[buffer(0)]],
    const device uchar*    w13_s   [[buffer(1)]],
    const device uchar*    w13_b   [[buffer(2)]],
    const device float*    x_in    [[buffer(3)]],
    const device uint*     top_idx [[buffer(4)]],
    device float*          mid_out [[buffer(5)]],
    constant MoeNvfp4Params& p     [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint slot = tgid.y;
    if (slot >= p.M * p.K_top) return;
    const uint row = slot / p.K_top;
    const uint e   = top_idx[slot];

    const uint j0  = (tgid.x * 4u + sg) * 4u;
    const uint sub = lane >> 3u; // 0..3 -> unit j0 + sub
    const uint hl  = lane & 7u;  // 0..7 -> k = hl * 32 + 256*i
    const uint j   = j0 + sub;
    if (j0 >= p.I) return;

    const ulong rb   = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb   = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const ulong twoI = 2ul * p.I;
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;
    const device float* xp = x_in + ulong(row) * p.D;

    float g_acc = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float u_acc = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    if (j < p.I) {
        const ulong rg = ulong(2u * j);
        const ulong ru = rg + 1ul;
        const device uchar* w_g = ew + rg * rb; const device uchar* s_g = es + rg * sb; const device uchar* b_g = eb + rg * sb;
        const device uchar* w_u = ew + ru * rb; const device uchar* s_u = es + ru * sb; const device uchar* b_u = eb + ru * sb;
        for (uint k = hl * 32u; k < p.D; k += 256u) {
            const device float4* x4 = (const device float4*)(xp + k);
            ink_dot32_m4_pair_stream(w_g, s_g, b_g, w_u, s_u, b_u, k, FC_INK_QS, FC_INK_A16, align_ctrl, 1u,
                                     x4, x4, x4, x4,
                                     g_acc, dg1, dg2, dg3, u_acc, du1, du2, du3);
        }
    }

    g_acc += simd_shuffle_xor(g_acc, 4u); g_acc += simd_shuffle_xor(g_acc, 2u); g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 4u); u_acc += simd_shuffle_xor(u_acc, 2u); u_acc += simd_shuffle_xor(u_acc, 1u);
    if (hl == 0u && j < p.I) {
        const float act = (p.gate_cap * safe_tanh(g_acc / p.gate_cap)) * sigmoid_f32(g_acc)
                        * (p.up_cap   * safe_tanh(u_acc / p.up_cap));
        mid_out[ulong(slot) * p.I + j] = act;
    }
}

// Dynamic-quant MoE W2 + weighted combine across K_top experts, decode (M < 4).
// Zero-alloca streaming; 4 lanes/dot x 32 elems = 128 elems/iter (9 exact iters for I=1152!),
// 2 halves split K_top experts across 4 rows/SG = 16 rows/TG (matches test_inkling2_dynamic grid!).
// Grid: (ceil_div(D, 16), M, 1), TG: (32, 4, 1)
kernel void inkling_moe_w2_dyn(
    const device uchar*    w2_w    [[buffer(0)]],
    const device uchar*    w2_s    [[buffer(1)]],
    const device uchar*    w2_b    [[buffer(2)]],
    const device float*    mid_in  [[buffer(3)]],
    const device uint*     top_idx [[buffer(4)]],
    const device float*    top_w   [[buffer(5)]],
    device float*          out     [[buffer(6)]],
    constant MoeNvfp4Params& p     [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.D) return;

    const uint hl       = lane & 3u;        // 0..3 -> ki = hl * 32 + 128*i (9 exact iters for I=1152!)
    const uint row_sub  = (lane >> 2u) & 3u; // 0..3 -> o0 + row_sub
    const uint exp_half = lane >> 4u;       // 0 or 1 -> splits K_top experts across 2 SG halves
    const uint o        = o0 + row_sub;

    const ulong rb = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.I, FC_INK_QS);

    float total = 0.0f;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    if (o < p.D) {
        for (uint k = exp_half; k < p.K_top; k += 2u) {
            const uint slot = row * p.K_top + k;
            const uint e    = top_idx[slot];
            const float rw  = top_w[slot];
            const ulong er  = ulong(e) * p.D + ulong(o);
            const device uchar* rw_p = w2_w + er * rb;
            const device uchar* rs_p = w2_s + er * sb;
            const device uchar* rb_p = w2_b + er * sb;
            const device float* mp   = mid_in + ulong(slot) * p.I;

            float acc = 0.0f;
            for (uint ki = hl * 32u; ki < p.I; ki += 128u) {
                acc += ink_dot32_m1_stream(rw_p, rs_p, rb_p, ki, FC_INK_QS, FC_INK_A16, align_ctrl,
                                           (const device float4*)(mp + ki));
            }
            total = fma(acc, rw, total);
        }
    }

    total += simd_shuffle_xor(total, 16u); // combine exp_half 0 and 1
    total += simd_shuffle_xor(total, 2u);  // combine hl 0..3
    total += simd_shuffle_xor(total, 1u);
    if (exp_half == 0u && hl == 0u && o < p.D) {
        out[ulong(row) * p.D + o] = total;
    }
}

// High-occupancy parallel-expert MoE W2 decode (M < 4): ALL K_top experts run in parallel across 1,152 TGs!
// 8 lanes/row x 32 elems = 256 elems/iter (96 B contiguous Q3 loads!), writes weighted FP32 slot_out (72 KB in L2).
// Grid: (ceil_div(D, 16), M * K_top, 1), TG: (32, 4, 1)
kernel void inkling_moe_w2_dyn_slot(
    const device uchar*    w2_w     [[buffer(0)]],
    const device uchar*    w2_s     [[buffer(1)]],
    const device uchar*    w2_b     [[buffer(2)]],
    const device float*    mid_in   [[buffer(3)]],
    const device uint*     top_idx  [[buffer(4)]],
    const device float*    top_w    [[buffer(5)]],
    device float*          slot_out [[buffer(6)]],
    constant MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint slot = tgid.y;
    if (slot >= p.M * p.K_top) return;
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.D) return;

    const uint sub = lane >> 3u; // 0..3 -> row o0 + sub
    const uint hl  = lane & 7u;  // 0..7 -> ki = hl * 32 + 256*i (96 B contiguous Q3 loads!)
    const uint o   = o0 + sub;

    const uint e   = top_idx[slot];
    const ulong rb = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.I, FC_INK_QS);
    const ulong er = ulong(e) * p.D + ulong(min(o, p.D - 1u));
    const device uchar* rw_p = w2_w + er * rb;
    const device uchar* rs_p = w2_s + er * sb;
    const device uchar* rb_p = w2_b + er * sb;
    const device float* mp   = mid_in + ulong(slot) * p.I;
    const uint align_ctrl    = (p.use_act_quant >> 1u) & 7u;

    float acc = 0.0f;
    if (o < p.D) {
        for (uint ki = hl * 32u; ki < p.I; ki += 256u) {
            acc += ink_dot32_m1_stream(rw_p, rs_p, rb_p, ki, FC_INK_QS, FC_INK_A16, align_ctrl,
                                       (const device float4*)(mp + ki));
        }
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (hl == 0u && o < p.D) {
        slot_out[ulong(slot) * p.D + o] = acc * top_w[slot];
    }
}

// Dynamic-quant expert-grouped MoE W13 prefill (BM=8, BN=32, BK=32).
// Grid: (ceil_div(2*I, 32), E, 1), TG: (128, 1, 1)
kernel void inkling_moe_w13_dyn_grouped(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device float*    x_in         [[buffer(3)]],
    const device uint*     exp_count    [[buffer(4)]],
    const device uint*     exp_offset   [[buffer(5)]],
    const device uint*     sorted_slots [[buffer(6)]],
    device float*          mid_out      [[buffer(7)]],
    constant MoeNvfp4Params& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint e   = tgid.y;
    const uint cnt = exp_count[e];
    if (cnt == 0u) return;

    const uint n0   = tgid.x * 32u;
    const uint twoI = 2u * p.I;
    if (n0 >= twoI) return;

    const uint start = exp_offset[e];
    const ulong rb = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    alignas(16) threadgroup half  sA[8][36];
    alignas(16) threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];
    threadgroup uint  s_slots[8];
    threadgroup uint  s_rows[8];

    const uint ab = tid >> 4u;
    const uint ak = (tid & 15u) * 2u;
    const uint br = tid >> 1u;
    const uint bh = tid & 1u;
    const uint gn = n0 + br;

    for (uint base = 0u; base < cnt; base += 8u) {
        const uint tb = min(8u, cnt - base);
        if (tid < tb) {
            const uint sl = sorted_slots[start + base + tid];
            s_slots[tid] = sl;
            s_rows[tid]  = sl / p.K_top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            if (ab < tb) {
                const device float* xp = x_in + ulong(s_rows[ab]) * p.D + k0 + ak;
                sA[ab][ak + 0u] = clamp_f16(xp[0]);
                sA[ab][ak + 1u] = clamp_f16(xp[1]);
            } else {
                sA[ab][ak + 0u] = half(0.0h);
                sA[ab][ak + 1u] = half(0.0h);
            }

            if (tid < 64u) {
                threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);
                if (gn < twoI) {
                    const ulong ri = ulong(gn);
                    ink_dequant16_to_tg(ew + ri * rb, es + ri * sb, eb + ri * sb,
                                        k0 + bh * 16u, FC_INK_QS, FC_INK_A16, sb_dst);
                } else {
                    sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h);
                    sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &sA[0][kk], 36);
                simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &sOut[0][sg * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint j_loc  = tid & 15u;
        const uint j_glob = (n0 >> 1u) + j_loc;
        if (ab < tb && j_glob < p.I) {
            const float g = sOut[ab][2u * j_loc + 0u];
            const float u = sOut[ab][2u * j_loc + 1u];
            mid_out[ulong(s_slots[ab]) * p.I + j_glob] =
                (p.gate_cap * safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
              * (p.up_cap   * safe_tanh(u / p.up_cap));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Dynamic-quant expert-grouped MoE W2 prefill (BM=8, BN=32, BK=32).
// Grid: (ceil_div(D, 32), E, 1), TG: (128, 1, 1)
kernel void inkling_moe_w2_dyn_grouped(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device float*    mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     exp_count    [[buffer(5)]],
    const device uint*     exp_offset   [[buffer(6)]],
    const device uint*     sorted_slots [[buffer(7)]],
    device float*          slot_out     [[buffer(8)]],
    constant MoeNvfp4Params& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint e   = tgid.y;
    const uint cnt = exp_count[e];
    if (cnt == 0u) return;

    const uint n0 = tgid.x * 32u;
    if (n0 >= p.D) return;

    const uint start = exp_offset[e];
    const ulong rb = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.I, FC_INK_QS);
    const device uchar* ew = w2_w + ulong(e) * p.D * rb;
    const device uchar* es = w2_s + ulong(e) * p.D * sb;
    const device uchar* eb = w2_b + ulong(e) * p.D * sb;

    alignas(16) threadgroup half  sA[8][36];
    alignas(16) threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];
    threadgroup uint  s_slots[8];

    const uint ab = tid >> 4u;
    const uint ak = (tid & 15u) * 2u;
    const uint br = tid >> 1u;
    const uint bh = tid & 1u;
    const uint gn = n0 + br;

    for (uint base = 0u; base < cnt; base += 8u) {
        const uint tb = min(8u, cnt - base);
        if (tid < tb) s_slots[tid] = sorted_slots[start + base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.I; k0 += 32u) {
            if (ab < tb) {
                const device float* mp = mid_in + ulong(s_slots[ab]) * p.I + k0 + ak;
                sA[ab][ak + 0u] = clamp_f16(mp[0]);
                sA[ab][ak + 1u] = clamp_f16(mp[1]);
            } else {
                sA[ab][ak + 0u] = half(0.0h);
                sA[ab][ak + 1u] = half(0.0h);
            }

            if (tid < 64u) {
                threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);
                if (gn < p.D) {
                    const ulong ri = ulong(gn);
                    ink_dequant16_to_tg(ew + ri * rb, es + ri * sb, eb + ri * sb,
                                        k0 + bh * 16u, FC_INK_QS, FC_INK_A16, sb_dst);
                } else {
                    sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h);
                    sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &sA[0][kk], 36);
                simdgroup_load(b, &sB[sg * 8u][kk], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &sOut[0][sg * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ab < tb) {
            const uint sl = s_slots[ab];
            const float eff = top_w[sl];
            if (n0 + ak + 0u < p.D) slot_out[ulong(sl) * p.D + n0 + ak + 0u] = sOut[ab][ak + 0u] * eff;
            if (n0 + ak + 1u < p.D) slot_out[ulong(sl) * p.D + n0 + ak + 1u] = sOut[ab][ak + 1u] * eff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// High-Throughput Dynamic MoE Worklist Sort + Small-Batch Grouped GEMV + BM=32/BN=64/BK=64 Prefill
// ============================================================================

// 512-thread SWAR 4-expert-per-uint bucket sort + flat 32-token worklist items[n_items].
// Packs top_idx into TG s_idx[1024] (4 KiB), runs 4 stripes x 128 experts in parallel with popcount.
// Grid: (1, 1, 1), TG: (512, 1, 1)
kernel void inkling_moe_group_sort_items(
    const device uint* top_idx      [[buffer(0)]],
    device uint*       exp_count    [[buffer(1)]], // [E]
    device uint*       exp_offset   [[buffer(2)]], // [E]
    device uint*       sorted_slots [[buffer(3)]], // [M * K_top]
    device uint4*      items        [[buffer(4)]], // [max_items]
    device uint*       n_items      [[buffer(5)]], // [1]
    constant MoeGroupParams& p      [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_idx[1024];    // 4,096 B: 4 packed uint8 expert ids per uint (<= 4096 slots)
    threadgroup uint s_part[4][128]; // 2,048 B: per-stripe count & intra-expert offset
    threadgroup uint s_cnt[128];
    threadgroup uint s_off[128];
    threadgroup uint s_it_off[128];

    if (p.E <= 128u && p.total_slots <= 4096u) {
        const uint n_u32 = (p.total_slots + 3u) >> 2u;
        for (uint i = tid; i < n_u32; i += 512u) {
            const uint b = i << 2u;
            const uint v0 = (b + 0u < p.total_slots) ? (top_idx[b + 0u] & 0xFFu) : 0xFFu;
            const uint v1 = (b + 1u < p.total_slots) ? (top_idx[b + 1u] & 0xFFu) : 0xFFu;
            const uint v2 = (b + 2u < p.total_slots) ? (top_idx[b + 2u] & 0xFFu) : 0xFFu;
            const uint v3 = (b + 3u < p.total_slots) ? (top_idx[b + 3u] & 0xFFu) : 0xFFu;
            s_idx[i] = v0 | (v1 << 8u) | (v2 << 16u) | (v3 << 24u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint e      = tid & 127u;
        const uint st     = tid >> 7u; // 0..3
        const uint per_st = (n_u32 + 3u) >> 2u;
        const uint lo     = min(n_u32, st * per_st);
        const uint hi     = min(n_u32, lo + per_st);
        const uint target = e * 0x01010101u;

        uint lcnt = 0u;
        if (e < p.E) {
            for (uint i = lo; i < hi; ++i) {
                uint x = s_idx[i] ^ target;
                x |= (x >> 4u);
                x |= (x >> 2u);
                x |= (x >> 1u);
                lcnt += popcount((~x) & 0x01010101u);
            }
            s_part[st][e] = lcnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.E) {
            const uint c0 = s_part[0][tid];
            const uint c1 = s_part[1][tid];
            const uint c2 = s_part[2][tid];
            const uint c3 = s_part[3][tid];
            const uint tot = c0 + c1 + c2 + c3;
            s_cnt[tid]     = tot;
            exp_count[tid] = tot;
            s_part[0][tid] = 0u;
            s_part[1][tid] = c0;
            s_part[2][tid] = c0 + c1;
            s_part[3][tid] = c0 + c1 + c2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint running = 0u;
            uint nit = 0u;
            for (uint ex = 0u; ex < p.E; ++ex) {
                const uint c = s_cnt[ex];
                s_off[ex]    = running;
                exp_offset[ex] = running;
                s_it_off[ex] = nit;
                running += c;
                nit += (c + 31u) >> 5u;
            }
            n_items[0] = nit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.E) {
            const uint c = s_cnt[tid];
            const uint off = s_off[tid];
            uint io = s_it_off[tid];
            for (uint base = 0u; base < c; base += 32u) {
                items[io++] = uint4(tid, off + base, min(32u, c - base), 0u);
            }
        }
        if (e < p.E && lcnt > 0u) {
            uint pos = s_off[e] + s_part[st][e];
            for (uint i = lo; i < hi; ++i) {
                uint x = s_idx[i] ^ target;
                x |= (x >> 4u);
                x |= (x >> 2u);
                x |= (x >> 1u);
                const uint m = (~x) & 0x01010101u;
                if (m != 0u) {
                    const uint b = i << 2u;
                    if (m & 0x00000001u) sorted_slots[pos++] = b + 0u;
                    if (m & 0x00000100u) sorted_slots[pos++] = b + 1u;
                    if (m & 0x00010000u) sorted_slots[pos++] = b + 2u;
                    if (m & 0x01000000u) sorted_slots[pos++] = b + 3u;
                }
            }
        }
        return;
    }

    // General fallback for > 4096 slots or > 128 experts
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint s = 0u; s < p.total_slots; ++s) {
            if (top_idx[s] == tid) ++cnt;
        }
        s_cnt[tid] = cnt;
        exp_count[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        uint nit = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = s_cnt[e];
            s_off[e] = running;
            exp_offset[e] = running;
            for (uint base = 0u; base < c; base += 32u) {
                items[nit++] = uint4(e, running + base, min(32u, c - base), 0u);
            }
            running += c;
        }
        n_items[0] = nit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.E && cnt > 0u) {
        uint pos = s_off[tid];
        for (uint s = 0u; s < p.total_slots; ++s) {
            if (top_idx[s] == tid) sorted_slots[pos++] = s;
        }
    }
}

// Small-batch (M = 4..15, e.g., MTP verify M=4!) worklist-driven zero-alloca streaming GEMV for W13 + SwiGLU.
// Dispatched ONLY over active worklist items[n_items] (~22 vs 128 experts -> 0 dead TGs!), with fast tb == 1 path.
// Grid: (ceil_div(I, 16), max_items, 1), TG: (32, 4, 1)
kernel void inkling_moe_w13_dyn_grp_gemv(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device float*    x_in         [[buffer(3)]],
    const device uint*     sorted_slots [[buffer(4)]],
    const device uint4*    items        [[buffer(5)]],
    const device uint*     n_items      [[buffer(6)]],
    device float*          mid_out      [[buffer(7)]],
    constant MoeNvfp4Params& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint cnt   = item.z;
    if (cnt == 0u) return;

    const uint j0  = (tgid.x * 4u + sg) * 4u;
    if (j0 >= p.I) return;
    const uint sub = lane >> 3u;
    const uint hl  = lane & 7u;
    const uint j   = j0 + sub;

    const ulong rb   = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb   = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const ulong twoI = 2ul * p.I;
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    const ulong rg = ulong(2u * min(j, p.I - 1u));
    const ulong ru = rg + 1ul;
    const device uchar* w_g = ew + rg * rb; const device uchar* s_g = es + rg * sb; const device uchar* b_g = eb + rg * sb;
    const device uchar* w_u = ew + ru * rb; const device uchar* s_u = es + ru * sb; const device uchar* b_u = eb + ru * sb;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;

    // Fast path for single-token active experts (~70% of items at M=4!): minimal registers, 0 branches in K-loop!
    if (cnt == 1u) {
        const uint s0 = sorted_slots[start];
        const device float* x0 = x_in + ulong(s0 / p.K_top) * p.D;
        float g0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float u0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
        if (j < p.I) {
            for (uint k = hl * 32u; k < p.D; k += 256u) {
                const device float4* x4 = (const device float4*)(x0 + k);
                ink_dot32_m4_pair_stream(w_g, s_g, b_g, w_u, s_u, b_u, k, FC_INK_QS, FC_INK_A16, align_ctrl, 1u,
                                         x4, x4, x4, x4, g0, dg1, dg2, dg3, u0, du1, du2, du3);
            }
        }
        g0 += simd_shuffle_xor(g0, 4u); g0 += simd_shuffle_xor(g0, 2u); g0 += simd_shuffle_xor(g0, 1u);
        u0 += simd_shuffle_xor(u0, 4u); u0 += simd_shuffle_xor(u0, 2u); u0 += simd_shuffle_xor(u0, 1u);
        if (hl == 0u && j < p.I) {
            mid_out[ulong(s0) * p.I + j] = (p.gate_cap * safe_tanh(g0 / p.gate_cap)) * sigmoid_f32(g0)
                                         * (p.up_cap   * safe_tanh(u0 / p.up_cap));
        }
        return;
    }

    for (uint base = 0u; base < cnt; base += 4u) {
        const uint tb = min(4u, cnt - base);
        const uint s0 = sorted_slots[start + base + 0u];
        const uint s1 = (tb > 1u) ? sorted_slots[start + base + 1u] : s0;
        const uint s2 = (tb > 2u) ? sorted_slots[start + base + 2u] : s0;
        const uint s3 = (tb > 3u) ? sorted_slots[start + base + 3u] : s0;

        const device float* x0 = x_in + ulong(s0 / p.K_top) * p.D;
        const device float* x1 = x_in + ulong(s1 / p.K_top) * p.D;
        const device float* x2 = x_in + ulong(s2 / p.K_top) * p.D;
        const device float* x3 = x_in + ulong(s3 / p.K_top) * p.D;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        if (j < p.I) {
            for (uint k = hl * 32u; k < p.D; k += 256u) {
                ink_dot32_m4_pair_stream(w_g, s_g, b_g, w_u, s_u, b_u, k, FC_INK_QS, FC_INK_A16, align_ctrl, tb,
                                         (const device float4*)(x0 + k), (const device float4*)(x1 + k),
                                         (const device float4*)(x2 + k), (const device float4*)(x3 + k),
                                         g0, g1, g2, g3, u0, u1, u2, u3);
            }
        }
        #define INK_W13_OUT(G, U, SL) do { \
            float _g = (G), _u = (U); \
            _g += simd_shuffle_xor(_g, 4u); _g += simd_shuffle_xor(_g, 2u); _g += simd_shuffle_xor(_g, 1u); \
            _u += simd_shuffle_xor(_u, 4u); _u += simd_shuffle_xor(_u, 2u); _u += simd_shuffle_xor(_u, 1u); \
            if (hl == 0u && j < p.I) { \
                mid_out[ulong((SL)) * p.I + j] = (p.gate_cap * safe_tanh(_g / p.gate_cap)) * sigmoid_f32(_g) \
                                               * (p.up_cap   * safe_tanh(_u / p.up_cap)); \
            } \
        } while (0)
        INK_W13_OUT(g0, u0, s0);
        if (tb > 1u) INK_W13_OUT(g1, u1, s1);
        if (tb > 2u) INK_W13_OUT(g2, u2, s2);
        if (tb > 3u) INK_W13_OUT(g3, u3, s3);
        #undef INK_W13_OUT
    }
}

// Small-batch (M = 4..15) worklist-driven zero-alloca streaming GEMV for W2 -> weighted slot_out.
// 8 lanes/row x 32 elems = 256 elems/iter (96 B contiguous Q3 loads!), dispatched ONLY over items[n_items]!
// Grid: (ceil_div(D, 16), max_items, 1), TG: (32, 4, 1)
kernel void inkling_moe_w2_dyn_grp_gemv(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device float*    mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     sorted_slots [[buffer(5)]],
    const device uint4*    items        [[buffer(6)]],
    const device uint*     n_items      [[buffer(7)]],
    device float*          slot_out     [[buffer(8)]],
    constant MoeNvfp4Params& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint cnt   = item.z;
    if (cnt == 0u) return;

    const uint o0  = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.D) return;
    const uint sub = lane >> 3u; // 0..3 -> row o0 + sub
    const uint hl  = lane & 7u;  // 0..7 -> ki = hl * 32 + 256*i (96 B contiguous Q3 loads!)
    const uint o   = o0 + sub;

    const ulong rb   = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb   = qscheme_scale_row_bytes(p.I, FC_INK_QS);
    const ulong er   = ulong(e) * p.D + ulong(min(o, p.D - 1u));
    const device uchar* rw  = w2_w + er * rb;
    const device uchar* rs  = w2_s + er * sb;
    const device uchar* rbi = w2_b + er * sb;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;

    if (cnt == 1u) {
        const uint s0 = sorted_slots[start];
        const device float* m0 = mid_in + ulong(s0) * p.I;
        float a0 = 0.0f;
        if (o < p.D) {
            for (uint ki = hl * 32u; ki < p.I; ki += 256u) {
                a0 += ink_dot32_m1_stream(rw, rs, rbi, ki, FC_INK_QS, FC_INK_A16, align_ctrl,
                                          (const device float4*)(m0 + ki));
            }
        }
        a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);
        if (hl == 0u && o < p.D) slot_out[ulong(s0) * p.D + o] = a0 * top_w[s0];
        return;
    }

    for (uint base = 0u; base < cnt; base += 4u) {
        const uint tb = min(4u, cnt - base);
        const uint s0 = sorted_slots[start + base + 0u];
        const uint s1 = (tb > 1u) ? sorted_slots[start + base + 1u] : s0;
        const uint s2 = (tb > 2u) ? sorted_slots[start + base + 2u] : s0;
        const uint s3 = (tb > 3u) ? sorted_slots[start + base + 3u] : s0;

        const device float* m0 = mid_in + ulong(s0) * p.I;
        const device float* m1 = mid_in + ulong(s1) * p.I;
        const device float* m2 = mid_in + ulong(s2) * p.I;
        const device float* m3 = mid_in + ulong(s3) * p.I;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (o < p.D) {
            for (uint ki = hl * 32u; ki < p.I; ki += 256u) {
                ink_dot32_m4_stream(rw, rs, rbi, ki, FC_INK_QS, FC_INK_A16, align_ctrl, tb,
                                    (const device float4*)(m0 + ki), (const device float4*)(m1 + ki),
                                    (const device float4*)(m2 + ki), (const device float4*)(m3 + ki),
                                    a0, a1, a2, a3);
            }
        }
        #define INK_W2_OUT(A, SL) do { \
            float _v = (A); \
            _v += simd_shuffle_xor(_v, 4u); _v += simd_shuffle_xor(_v, 2u); _v += simd_shuffle_xor(_v, 1u); \
            if (hl == 0u && o < p.D) slot_out[ulong((SL)) * p.D + o] = _v * top_w[(SL)]; \
        } while (0)
        INK_W2_OUT(a0, s0);
        if (tb > 1u) INK_W2_OUT(a1, s1);
        if (tb > 2u) INK_W2_OUT(a2, s2);
        if (tb > 3u) INK_W2_OUT(a3, s3);
        #undef INK_W2_OUT
    }
}

// Software-pipelined FP16-X Metal 3.0 MoE W13 prefill (BM=32, BN=128, BK=32, 10.25 KiB TG mem = 3 TGs/core!).
// 1 thread = 1 full 32-elem weight row (128 rows/TG -> 2x less sA traffic!), overlaps next k+32 global loads
// with 32x128x32 MMA, skips empty row blocks, writes FP16 mid_out directly from registers!
// Grid: (ceil_div(2*I, 128), max_items, 1), TG: (128, 1, 1)
kernel void inkling_moe_w13_dyn_grp128_f16(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device half*     x_in         [[buffer(3)]],
    const device uint*     sorted_slots [[buffer(4)]],
    const device uint4*    items        [[buffer(5)]],
    const device uint*     n_items      [[buffer(6)]],
    device half*           mid_out      [[buffer(7)]],
    constant MoeNvfp4Params& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0   = tgid.x * 128u;
    const uint twoI = 2u * p.I;
    if (n0 >= twoI) return;

    const ulong rb = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    alignas(16) threadgroup half sA[32][32];  // 2,048 B
    alignas(16) threadgroup half sB[128][32]; // 8,192 B -> 10.25 KiB total = 3 TGs/core!
    threadgroup uint s_slots[32];
    threadgroup uint s_rows[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_rows[tid]  = sl / p.K_top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar = tid >> 2u;       // 0..31 (32 tokens)
    const uint ac = (tid & 3u) * 8u; // 0, 8, 16, 24 (1 uint4 = 8 halfs per thread!)
    const bool aok = (ar < tb);
    const device half* x_row = x_in + ulong(aok ? s_rows[ar] : 0u) * p.D + ac;

    const uint gn    = n0 + tid;     // 1 thread = 1 full 32-elem weight row!
    const bool gn_ok = (gn < twoI);
    const ulong w_ri = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + w_ri * rb;
    const device uchar* row_s = es + w_ri * sb;
    const device uchar* row_b = eb + w_ri * sb;

    const uint nrb        = (tb + 7u) >> 3u;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    const uint sg_n       = sg * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #define INK_G128_MMA() do { \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 bm[4]; \
            _Pragma("clang loop unroll(full)") \
            for (uint c = 0u; c < 4u; ++c) simdgroup_load(bm[c], &sB[sg_n + c * 8u][kk], 32, ulong2(0, 0), true); \
            _Pragma("clang loop unroll(full)") \
            for (uint rb_i = 0u; rb_i < 4u; ++rb_i) { \
                if (rb_i < nrb) { \
                    simdgroup_half8x8 a; \
                    simdgroup_load(a, &sA[rb_i * 8u][kk], 32); \
                    _Pragma("clang loop unroll(full)") \
                    for (uint c = 0u; c < 4u; ++c) \
                        simdgroup_multiply_accumulate(acc[rb_i][c], a, bm[c], acc[rb_i][c]); \
                } \
            } \
        } \
    } while (0)

    const uint bc = qscheme_bits_code(FC_INK_QS);
    if (bc == QSCHEME_BITS_Q3) {
        uint4 xa = aok ? *(const device uint4*)x_row : uint4(0u);
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        half2 sc2 = half2(0.0h), bi2 = half2(0.0h);
        if (gn_ok) {
            ink_ld_w3(row_w, FC_INK_A16, align_ctrl, w0, w1, w2);
            sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s))));
            bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b))));
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_q3_h2(w0, w1, w2, sc2, bi2, sb_d);
            else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.D);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(x_row + kn);
                if (gn_ok) {
                    ink_ld_w3(row_w + ((ulong(kn) * 3ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul))));
                }
            }
            INK_G128_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                if (gn_ok) ink_dequant32_q3_h2(w0, w1, w2, sc2, bi2, sb_d);
                else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q4) {
        uint4 xa = aok ? *(const device uint4*)x_row : uint4(0u);
        uint4 uq = gn_ok ? ink_ld_w4(row_w, FC_INK_A16, align_ctrl) : uint4(0u);
        half2 sc2 = gn_ok ? half2(half(tfc_bf16f(tfc_ld_u16_b(row_s)))) : half2(0.0h);
        half2 bi2 = gn_ok ? half2(half(tfc_bf16f(tfc_ld_u16_b(row_b)))) : half2(0.0h);
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_q4_h2(uq, sc2, bi2, sb_d);
            else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.D);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(x_row + kn);
                if (gn_ok) {
                    uq = ink_ld_w4(row_w + (ulong(kn) >> 1u), FC_INK_A16, align_ctrl);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul))));
                }
            }
            INK_G128_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                if (gn_ok) ink_dequant32_q4_h2(uq, sc2, bi2, sb_d);
                else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q8) {
        uint4 xa = aok ? *(const device uint4*)x_row : uint4(0u);
        uint4 u0 = uint4(0u), u1 = uint4(0u);
        float sc = 0.0f, bi = 0.0f;
        if (gn_ok) {
            ink_ld_w8(row_w, FC_INK_A16, align_ctrl, u0, u1);
            sc = tfc_bf16f(tfc_ld_u16_b(row_s));
            bi = tfc_bf16f(tfc_ld_u16_b(row_b));
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            const float4 sc4 = float4(sc), bi4 = float4(bi);
            if (gn_ok) {
                sb_d[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
                sb_d[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
                sb_d[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
                sb_d[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
                sb_d[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
                sb_d[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
                sb_d[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
                sb_d[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
            } else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.D);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(x_row + kn);
                if (gn_ok) {
                    ink_ld_w8(row_w + ulong(kn), FC_INK_A16, align_ctrl, u0, u1);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
                    bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
                }
            }
            INK_G128_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                const float4 sc4 = float4(sc), bi4 = float4(bi);
                if (gn_ok) {
                    sb_d[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
                    sb_d[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
                    sb_d[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
                    sb_d[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
                    sb_d[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
                    sb_d[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
                    sb_d[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
                    sb_d[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
                } else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(x_row + k0) : uint4(0u);
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_to_tg(row_w, row_s, row_b, k0, FC_INK_QS, FC_INK_A16, align_ctrl, sb_d);
            else ink_zero_h4x8(sb_d);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            INK_G128_MMA();
        }
    }
    #undef INK_G128_MMA

    // Direct register epilogue: fn is even (0,2,4,6), so thread_elements()[0]=gate (2j), [1]=up (2j+1)!
    const uint qid    = lane >> 2u;
    const uint fm     = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn     = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = (n0 + sg_n) >> 1u;
    #pragma clang loop unroll(full)
    for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
        const uint lm = rb_i * 8u + fm;
        if (rb_i < nrb && lm < tb) {
            const ulong dst_row = ulong(s_slots[lm]) * p.I;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint j_glob = j_base + c * 4u + (fn >> 1u);
                if (j_glob < p.I) {
                    const float g = acc[rb_i][c].thread_elements()[0];
                    const float u = acc[rb_i][c].thread_elements()[1];
                    const float act = (p.gate_cap * safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
                                    * (p.up_cap   * safe_tanh(u / p.up_cap));
                    mid_out[dst_row + j_glob] = half(act);
                }
            }
        }
    }
}

// Software-pipelined FP16 Metal 3.0 MoE W2 prefill (BM=32, BN=128, BK=32, 10.25 KiB TG mem = 3 TGs/core!).
// Reads FP16 mid_in, overlaps next k+32 loads with MMA, writes weighted FP16 slot_out directly from registers!
// Grid: (ceil_div(D, 128), max_items, 1), TG: (128, 1, 1)
kernel void inkling_moe_w2_dyn_grp128_f16(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device half*     mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     sorted_slots [[buffer(5)]],
    const device uint4*    items        [[buffer(6)]],
    const device uint*     n_items      [[buffer(7)]],
    device half*           slot_out     [[buffer(8)]],
    constant MoeNvfp4Params& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0 = tgid.x * 128u;
    if (n0 >= p.D) return;

    const ulong rb = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.I, FC_INK_QS);
    const device uchar* ew = w2_w + ulong(e) * p.D * rb;
    const device uchar* es = w2_s + ulong(e) * p.D * sb;
    const device uchar* eb = w2_b + ulong(e) * p.D * sb;

    alignas(16) threadgroup half sA[32][32];  // 2,048 B
    alignas(16) threadgroup half sB[128][32]; // 8,192 B -> 10.25 KiB total = 3 TGs/core!
    threadgroup uint  s_slots[32];
    threadgroup float s_tw[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_tw[tid]    = top_w[sl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar = tid >> 2u;       // 0..31
    const uint ac = (tid & 3u) * 8u; // 0, 8, 16, 24
    const bool aok = (ar < tb);
    const device half* m_row = mid_in + ulong(aok ? s_slots[ar] : 0u) * p.I + ac;

    const uint gn    = n0 + tid;
    const bool gn_ok = (gn < p.D);
    const ulong w_ri = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + w_ri * rb;
    const device uchar* row_s = es + w_ri * sb;
    const device uchar* row_b = eb + w_ri * sb;

    const uint nrb        = (tb + 7u) >> 3u;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    const uint sg_n       = sg * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #define INK_G128_W2_MMA() do { \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 bm[4]; \
            _Pragma("clang loop unroll(full)") \
            for (uint c = 0u; c < 4u; ++c) simdgroup_load(bm[c], &sB[sg_n + c * 8u][kk], 32, ulong2(0, 0), true); \
            _Pragma("clang loop unroll(full)") \
            for (uint rb_i = 0u; rb_i < 4u; ++rb_i) { \
                if (rb_i < nrb) { \
                    simdgroup_half8x8 a; \
                    simdgroup_load(a, &sA[rb_i * 8u][kk], 32); \
                    _Pragma("clang loop unroll(full)") \
                    for (uint c = 0u; c < 4u; ++c) \
                        simdgroup_multiply_accumulate(acc[rb_i][c], a, bm[c], acc[rb_i][c]); \
                } \
            } \
        } \
    } while (0)

    const uint bc = qscheme_bits_code(FC_INK_QS);
    if (bc == QSCHEME_BITS_Q3) {
        uint4 xa = aok ? *(const device uint4*)m_row : uint4(0u);
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        half2 sc2 = half2(0.0h), bi2 = half2(0.0h);
        if (gn_ok) {
            ink_ld_w3(row_w, FC_INK_A16, align_ctrl, w0, w1, w2);
            sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s))));
            bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b))));
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_q3_h2(w0, w1, w2, sc2, bi2, sb_d);
            else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.I; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.I);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(m_row + kn);
                if (gn_ok) {
                    ink_ld_w3(row_w + ((ulong(kn) * 3ul) >> 3u), FC_INK_A16, align_ctrl, w0, w1, w2);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul))));
                }
            }
            INK_G128_W2_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                if (gn_ok) ink_dequant32_q3_h2(w0, w1, w2, sc2, bi2, sb_d);
                else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q4) {
        uint4 xa = aok ? *(const device uint4*)m_row : uint4(0u);
        uint4 uq = gn_ok ? ink_ld_w4(row_w, FC_INK_A16, align_ctrl) : uint4(0u);
        half2 sc2 = gn_ok ? half2(half(tfc_bf16f(tfc_ld_u16_b(row_s)))) : half2(0.0h);
        half2 bi2 = gn_ok ? half2(half(tfc_bf16f(tfc_ld_u16_b(row_b)))) : half2(0.0h);
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_q4_h2(uq, sc2, bi2, sb_d);
            else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.I; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.I);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(m_row + kn);
                if (gn_ok) {
                    uq = ink_ld_w4(row_w + (ulong(kn) >> 1u), FC_INK_A16, align_ctrl);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul))));
                    bi2 = half2(half(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul))));
                }
            }
            INK_G128_W2_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                if (gn_ok) ink_dequant32_q4_h2(uq, sc2, bi2, sb_d);
                else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (bc == QSCHEME_BITS_Q8) {
        uint4 xa = aok ? *(const device uint4*)m_row : uint4(0u);
        uint4 u0 = uint4(0u), u1 = uint4(0u);
        float sc = 0.0f, bi = 0.0f;
        if (gn_ok) {
            ink_ld_w8(row_w, FC_INK_A16, align_ctrl, u0, u1);
            sc = tfc_bf16f(tfc_ld_u16_b(row_s));
            bi = tfc_bf16f(tfc_ld_u16_b(row_b));
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        {
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            const float4 sc4 = float4(sc), bi4 = float4(bi);
            if (gn_ok) {
                sb_d[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
                sb_d[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
                sb_d[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
                sb_d[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
                sb_d[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
                sb_d[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
                sb_d[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
                sb_d[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
            } else ink_zero_h4x8(sb_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.I; k0 += 32u) {
            const uint kn = k0 + 32u;
            const bool has_nxt = (kn < p.I);
            if (has_nxt) {
                if (aok) xa = *(const device uint4*)(m_row + kn);
                if (gn_ok) {
                    ink_ld_w8(row_w + ulong(kn), FC_INK_A16, align_ctrl, u0, u1);
                    const uint gi = qscheme_group_idx(kn, FC_INK_QS);
                    sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
                    bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
                }
            }
            INK_G128_W2_MMA();
            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(&sA[ar][ac]) = xa;
                threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
                const float4 sc4 = float4(sc), bi4 = float4(bi);
                if (gn_ok) {
                    sb_d[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
                    sb_d[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
                    sb_d[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
                    sb_d[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
                    sb_d[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
                    sb_d[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
                    sb_d[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
                    sb_d[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
                } else ink_zero_h4x8(sb_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint k0 = 0u; k0 < p.I; k0 += 32u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(m_row + k0) : uint4(0u);
            threadgroup half4* sb_d = (threadgroup half4*)(&sB[tid][0]);
            if (gn_ok) ink_dequant32_to_tg(row_w, row_s, row_b, k0, FC_INK_QS, FC_INK_A16, align_ctrl, sb_d);
            else ink_zero_h4x8(sb_d);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            INK_G128_W2_MMA();
        }
    }
    #undef INK_G128_W2_MMA

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
        const uint lm = rb_i * 8u + fm;
        if (rb_i < nrb && lm < tb) {
            const float eff = s_tw[lm];
            device half* dst = slot_out + ulong(s_slots[lm]) * p.D;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint col = n0 + sg_n + c * 8u + fn;
                const float v0 = acc[rb_i][c].thread_elements()[0] * eff;
                const float v1 = acc[rb_i][c].thread_elements()[1] * eff;
                if (col + 1u < p.D && (p.D & 1u) == 0u) {
                    *(device half2*)(dst + col) = clamp_f16x2(float2(v0, v1));
                } else if (col < p.D) {
                    dst[col] = clamp_f16(v0);
                    if (col + 1u < p.D) dst[col + 1u] = clamp_f16(v1);
                }
            }
        }
    }
}

// High-throughput Metal 3.0 worklist-driven MoE W13 prefill (BM=32, BN=64, BK=64, 12.5 KiB TG mem).
// ALL 128 threads load sA and dequantize sB (ink_dequant32_to_tg).
// 1x4 SG layout (sg_n = sg*16, acc[4][2]) skips empty row blocks; ZERO sOut epilogue (fn even -> (g, u) in regs!).
// Grid: (ceil_div(2*I, 64), max_items, 1), TG: (128, 1, 1)
kernel void inkling_moe_w13_dyn_grp32(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device float*    x_in         [[buffer(3)]],
    const device uint*     sorted_slots [[buffer(4)]],
    const device uint4*    items        [[buffer(5)]],
    const device uint*     n_items      [[buffer(6)]],
    device float*          mid_out      [[buffer(7)]],
    constant MoeNvfp4Params& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0   = tgid.x * 64u;
    const uint twoI = 2u * p.I;
    if (n0 >= twoI) return;

    const ulong rb = qscheme_row_bytes(p.D, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.D, FC_INK_QS);
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    alignas(16) threadgroup half sA[32][64]; // 4,096 B
    alignas(16) threadgroup half sB[64][64]; // 8,192 B
    threadgroup uint s_slots[32];
    threadgroup uint s_rows[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_rows[tid]  = sl / p.K_top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar = tid >> 2u;        // 0..31 (32 tokens)
    const uint ac = (tid & 3u) * 16u; // 0, 16, 32, 48
    const bool aok = (ar < tb);
    const device float* x_base = x_in + ulong(aok ? s_rows[ar] : 0u) * p.D;

    const uint br = tid >> 1u;        // 0..63 (64 output rows)
    const uint bc = (tid & 1u) * 32u; // 0 or 32
    const uint gn = n0 + br;
    const bool gn_ok = (gn < twoI);
    const ulong w_ri = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + w_ri * rb;
    const device uchar* row_s = es + w_ri * sb;
    const device uchar* row_b = eb + w_ri * sb;

    const uint nrb = (tb + 7u) >> 3u; // 1..4 blocks of 8 rows
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    simdgroup_float8x8 acc[4][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
        if (aok && (k0 + ac) < p.D) {
            const device float4* xp = (const device float4*)(x_base + k0 + ac);
            sa_dst[0] = clamp_f16x4(xp[0]);
            sa_dst[1] = clamp_f16x4(xp[1]);
            sa_dst[2] = clamp_f16x4(xp[2]);
            sa_dst[3] = clamp_f16x4(xp[3]);
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h);
            sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bc]);
        if (gn_ok && (k0 + bc) < p.D) {
            ink_dequant32_to_tg(row_w, row_s, row_b, k0 + bc, FC_INK_QS, FC_INK_A16, align_ctrl, sb_dst);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, &sB[sg * 16u + 0u][kk], 64, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg * 16u + 8u][kk], 64, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
                if (rb_i < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb_i * 8u][kk], 64);
                    simdgroup_multiply_accumulate(acc[rb_i][0], a, b0, acc[rb_i][0]);
                    simdgroup_multiply_accumulate(acc[rb_i][1], a, b1, acc[rb_i][1]);
                }
            }
        }
    }

    // Direct register epilogue: fn is even (0,2,4,6), so thread_elements()[0]=gate (2j), [1]=up (2j+1)!
    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = (n0 + sg * 16u) >> 1u;
    #pragma clang loop unroll(full)
    for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
        const uint lm = rb_i * 8u + fm;
        if (rb_i < nrb && lm < tb) {
            const ulong dst_row = ulong(s_slots[lm]) * p.I;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 2u; ++c) {
                const uint j_glob = j_base + c * 4u + (fn >> 1u);
                if (j_glob < p.I) {
                    const float g = acc[rb_i][c].thread_elements()[0];
                    const float u = acc[rb_i][c].thread_elements()[1];
                    mid_out[dst_row + j_glob] =
                        (p.gate_cap * safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
                      * (p.up_cap   * safe_tanh(u / p.up_cap));
                }
            }
        }
    }
}

// High-throughput Metal 3.0 worklist-driven MoE W2 prefill (BM=32, BN=64, BK=64, 12.4 KiB TG mem).
// Grid: (ceil_div(D, 64), max_items, 1), TG: (128, 1, 1)
kernel void inkling_moe_w2_dyn_grp32(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device float*    mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     sorted_slots [[buffer(5)]],
    const device uint4*    items        [[buffer(6)]],
    const device uint*     n_items      [[buffer(7)]],
    device float*          slot_out     [[buffer(8)]],
    constant MoeNvfp4Params& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0 = tgid.x * 64u;
    if (n0 >= p.D) return;

    const ulong rb = qscheme_row_bytes(p.I, FC_INK_QS);
    const ulong sb = qscheme_scale_row_bytes(p.I, FC_INK_QS);
    const device uchar* ew = w2_w + ulong(e) * p.D * rb;
    const device uchar* es = w2_s + ulong(e) * p.D * sb;
    const device uchar* eb = w2_b + ulong(e) * p.D * sb;

    alignas(16) threadgroup half sA[32][64]; // 4,096 B
    alignas(16) threadgroup half sB[64][64]; // 8,192 B
    threadgroup uint  s_slots[32];
    threadgroup float s_tw[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_tw[tid]    = top_w[sl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar = tid >> 2u;        // 0..31
    const uint ac = (tid & 3u) * 16u; // 0, 16, 32, 48
    const bool aok = (ar < tb);
    const device float* m_base = mid_in + ulong(aok ? s_slots[ar] : 0u) * p.I;

    const uint br = tid >> 1u;        // 0..63
    const uint bc = (tid & 1u) * 32u; // 0 or 32
    const uint gn = n0 + br;
    const bool gn_ok = (gn < p.D);
    const ulong w_ri = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + w_ri * rb;
    const device uchar* row_s = es + w_ri * sb;
    const device uchar* row_b = eb + w_ri * sb;

    const uint nrb = (tb + 7u) >> 3u;
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;
    simdgroup_float8x8 acc[4][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.I; k0 += 64u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
        if (aok && (k0 + ac) < p.I) {
            const device float4* mp = (const device float4*)(m_base + k0 + ac);
            sa_dst[0] = clamp_f16x4(mp[0]);
            sa_dst[1] = clamp_f16x4(mp[1]);
            sa_dst[2] = clamp_f16x4(mp[2]);
            sa_dst[3] = clamp_f16x4(mp[3]);
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h);
            sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bc]);
        if (gn_ok && (k0 + bc) < p.I) {
            ink_dequant32_to_tg(row_w, row_s, row_b, k0 + bc, FC_INK_QS, FC_INK_A16, align_ctrl, sb_dst);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, &sB[sg * 16u + 0u][kk], 64, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg * 16u + 8u][kk], 64, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
                if (rb_i < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb_i * 8u][kk], 64);
                    simdgroup_multiply_accumulate(acc[rb_i][0], a, b0, acc[rb_i][0]);
                    simdgroup_multiply_accumulate(acc[rb_i][1], a, b1, acc[rb_i][1]);
                }
            }
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint rb_i = 0u; rb_i < 4u; ++rb_i) {
        const uint lm = rb_i * 8u + fm;
        if (rb_i < nrb && lm < tb) {
            const float eff = s_tw[lm];
            device float* dst = slot_out + ulong(s_slots[lm]) * p.D;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 2u; ++c) {
                const uint col = n0 + sg * 16u + c * 8u + fn;
                if (col + 1u < p.D) {
                    *(device float2*)(dst + col) = float2(acc[rb_i][c].thread_elements()[0] * eff,
                                                          acc[rb_i][c].thread_elements()[1] * eff);
                } else if (col < p.D) {
                    dst[col] = acc[rb_i][c].thread_elements()[0] * eff;
                }
            }
        }
    }
}
