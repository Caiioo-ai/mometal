#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_math.h"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "mometal_q4.h"
#include "core/mometal_quant_scheme.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4 (MTLLanguageVersion4_0) Q4_AFFINE_G64 tiled prefill GEMM kernels,
// built on mpp::tensor_ops::matmul2d.
//
// Each kernel can stand in for its counterpart in shaders/common.metal:
//   - qmm_q4_g64_tiled_f16x_m4            (qmm_q4_g64_tiled_f16x)
//   - qmm_q4_g64_swiglu_f16x_m4           (qmm_q4_g64_swiglu_f16x)
//   - qmm_q4_g64_tiled_lmhead_max_f16x_m4 (qmm_q4_g64_tiled_lmhead_max_f16x)
//
// Buffer bindings, dispatch grids, threadgroup size (128 = 4 simdgroups), QmmParams
// and ArgmaxOut, and the FC_Q4_ALIGNED16 (30) function constant are the same.
// ============================================================================

inline uint4 q4_load_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint4*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    uint w2 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8)));
    uint w3 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12)));
    return uint4(w0, w1, w2, w3);
}

// Loads 32 consecutive FP16 activations into a threadgroup half4[8], zero past K.
inline void m4_load_x32(
    const device half* x_base,
    threadgroup half4* sa_dst,
    uint               k_a,
    uint               K,
    bool               gm_ok
) {
    if (gm_ok && k_a + 32u <= K && (K & 3u) == 0u) {
        const device half4* xp = (const device half4*)(x_base + k_a);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = xp[i];
    } else if (gm_ok && k_a < K) {
        const device half* xp = x_base + k_a;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b0 = k_a + i * 4u;
            sa_dst[i] = half4(
                (b0 + 0u < K) ? xp[i * 4u + 0u] : half(0.0h),
                (b0 + 1u < K) ? xp[i * 4u + 1u] : half(0.0h),
                (b0 + 2u < K) ? xp[i * 4u + 2u] : half(0.0h),
                (b0 + 3u < K) ? xp[i * 4u + 3u] : half(0.0h));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = half4(0.0h);
    }
}

// Dequantizes 32 Q4 nibbles (one uint4, half of a 64-wide group) into a threadgroup half4[8].
inline void m4_dequant_w32(
    const device uchar* W,
    const device uchar* S,
    const device uchar* B,
    threadgroup half4*  sb_dst,
    ulong               w_row,
    ulong               s_row,
    uint                k0,
    uint                h_idx,
    uint                KW,
    uint                K,
    bool                gn_ok
) {
    const uint k_b = k0 + h_idx * 32u;
    if (gn_ok && k_b < K) {
        const uint g  = k0 >> 6;
        const uint wi = (k0 >> 3) + h_idx * 4u;
        const half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
        const half2 bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
        const uint4 uq = (k_b + 32u <= K)
            ? q4_load_u32x4(W, w_row + wi)
            : q4_load_u32x4_tail(W, w_row, wi, KW);
        const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            const uint u = ws[w];
            // Subtract 1024.0h before multiplying by sc_h; folding it into the bias would round in FP16.
            const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
            half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
            if (k_b + w * 8u + 8u > K) {
                const uint kb = k_b + w * 8u;
                v0 = half4((kb + 0u < K) ? v0.x : half(0.0h), (kb + 1u < K) ? v0.y : half(0.0h),
                           (kb + 2u < K) ? v0.z : half(0.0h), (kb + 3u < K) ? v0.w : half(0.0h));
                v1 = half4((kb + 4u < K) ? v1.x : half(0.0h), (kb + 5u < K) ? v1.y : half(0.0h),
                           (kb + 6u < K) ? v1.z : half(0.0h), (kb + 7u < K) ? v1.w : half(0.0h));
            }
            sb_dst[w * 2u + 0u] = v0;
            sb_dst[w * 2u + 1u] = v1;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
    }
}

// ============================================================================
// qmm_q4_g64_tiled_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes, 4 simdgroups)
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    // Tile swizzle: GROUP_M = 8 consecutive threadgroups share one weight tile.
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
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 8,192 + 8,192 = 16,384 bytes of threadgroup memory.
    threadgroup half sA[64][64];
    threadgroup half sB[64][64];

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (2 threads per row, 32 elements each)
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 64>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                const ulong off = (ulong)gm * p.N + gn;
                const float v = cT[i];
                Y[off] = p.add_residual ? (Y[off] + v) : v;
            }
        }
    }
}

// ============================================================================
// qmm_q4_g64_swiglu_f16x_m4 (BM=64, BN=32, BK=64, 16,384 bytes, 4 simdgroups)
//    Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_swiglu_f16x_m4(
    const device uchar*  Wg    [[buffer(0)]],
    const device uchar*  Sg    [[buffer(1)]],
    const device uchar*  Bg    [[buffer(2)]],
    const device uchar*  Wu    [[buffer(3)]],
    const device uchar*  Su    [[buffer(4)]],
    const device uchar*  Bu    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device half*         Y     [[buffer(7)]],
    constant QmmParams&  p     [[buffer(8)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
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
    const uint n0 = n_tile * 32u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 8,192 + 4,096 + 4,096 = 16,384 bytes of threadgroup memory.
    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];

    const uint ar    = tid >> 1;      // 0..63
    const uint ah    = tid & 1u;      // 0..1
    const uint ac    = ah * 32u;      // 0 or 32
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    const bool is_u  = (tid >= 64u);
    const uint btid  = tid & 63u;
    const uint br    = btid >> 1;     // 0..31
    const uint bh    = btid & 1u;     // 0..1
    const uint bc    = bh * 32u;      // 0 or 32
    const uint gn_ld = n0 + br;
    const bool gn_ok = gn_ld < p.N;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[br][bc] : &sBg[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 64, 64>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 64, 32>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + ac, p.K, gm_ok);
        m4_dequant_w32(Wp, Sp, Bp, sb_dst, w_row, s_row, k0, bh, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                Y[(ulong)gm * p.N + gn] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// qmm_q4_g64_tiled_lmhead_max_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes)
//    Q4 LM head fused with a row argmax per 64-column tile, in the GEMM's tile memory.
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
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
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes: sA[64][64] and sB[64][64] during the GEMM, then reused as sOut[64][64] FP32 for the argmax.
    threadgroup uint4 sMem[1024];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 64u * 64u;

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(sA + r_loc * 64u + c_blk);
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + r_loc * 64u + c_blk);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(sA, extents<int32_t, 64, 64>());
    tB_t tB(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    // Store the FP32 tile into sMem, free after the GEMM, for a layout that does not depend on the device.
    // Two threads then reduce each row.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tO_t = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>;
    tO_t tO((threadgroup float*)sMem, extents<int32_t, 64, 64>());
    cT.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut = (threadgroup float*)sMem;
    const uint gm = m0 + r_loc;
    float bv = -INFINITY;
    uint  bi = 0u;
    if (gm < p.M) {
        const uint col_base = h_idx * 32u;
        threadgroup float* row_ptr = sOut + r_loc * 64u + col_base;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            const uint gn = n0 + col_base + c;
            if (gn < p.N) {
                const float v = row_ptr[c];
                if (is_finite_f32(v) && (v > bv || (v == bv && gn < bi))) {
                    bv = v;
                    bi = gn;
                }
            }
        }
    }
    // Threads 2*r_loc and 2*r_loc+1 share a simdgroup, so one simd_shuffle_xor merges them without a barrier.
    const float ov = simd_shuffle_xor(bv, 1);
    const uint  oi = simd_shuffle_xor(bi, 1);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
    }
    if (h_idx == 0u && gm < p.M) {
        parts[(ulong)gm * n_tg.x + n_tile] = ArgmaxOut{bi, bv};
    }
}

// ============================================================================
// Dynamic-Quantization & Routed MoE Prefill Metal 4.0 NAX Kernels
// Supports all 15 MLX affine schemes (bits in {3,4,5,6,8} x gs in {32,64,128})
// plus unquantized BF16/F16, specialized via FC_QUANT_SCHEME (slot 0).
// ============================================================================

constant uint FC_M4_QS_RAW [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_FC_M4_QS = is_function_constant_defined(FC_M4_QS_RAW);
constant uint FC_M4_QS     = HAS_FC_M4_QS ? FC_M4_QS_RAW : 0u;
constant uint FC_M4_QS0    = qscheme_lane(FC_M4_QS, 0u);
constant uint FC_M4_QS1    = qscheme_lane(FC_M4_QS, 1u);
constant uint FC_M4_QS2    = qscheme_lane(FC_M4_QS, 2u);
constant uint FC_M4_QS3    = qscheme_lane(FC_M4_QS, 3u);

constant bool FC_M4_MOE_A16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_M4_MOE_D   [[function_constant(FC_DIM_D)]];
constant uint FC_M4_MOE_E   [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_M4_MOE_K   [[function_constant(FC_TOP_K)]];
constant uint FC_M4_MOE_I   [[function_constant(FC_DIM_INTER)]];

struct M4MoeRt { uint M; };

__attribute__((always_inline)) inline ushort m4_ld_u16_b(const device uchar* p) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
}

__attribute__((always_inline)) inline uint m4_ld_u32_b(const device uchar* p, bool aligned4) {
    if (aligned4) return *(const device uint*)p;
    return as_type<uint>(uchar4(*(const device packed_uchar4*)p));
}

__attribute__((always_inline)) inline uint2 m4_ld_u32x2_b(const device uchar* p, bool aligned8) {
    if (aligned8) return *(const device uint2*)p;
    return uint2(m4_ld_u32_b(p, false), m4_ld_u32_b(p + 4u, false));
}

__attribute__((always_inline)) inline uint4 m4_ld_u32x4_b(const device uchar* p, bool aligned16) {
    if (aligned16) return *(const device uint4*)p;
    return uint4(m4_ld_u32_b(p, false), m4_ld_u32_b(p + 4u, false),
                 m4_ld_u32_b(p + 8u, false), m4_ld_u32_b(p + 12u, false));
}

__attribute__((always_inline)) inline void m4_ld_w3(const device uchar* p, bool aligned16, uint align_ctrl,
                     thread uint& w0, thread uint& w1, thread uint& w2) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) { w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; }
        else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3];
            w0 = (a >> sh) | (b << rsh); w1 = (b >> sh) | (c << rsh); w2 = (c >> sh) | (d << rsh);
        }
        return;
    }
    w0 = m4_ld_u32_b(p + 0u, aligned16);
    w1 = m4_ld_u32_b(p + 4u, aligned16);
    w2 = m4_ld_u32_b(p + 8u, aligned16);
}

__attribute__((always_inline)) inline uint4 m4_ld_w4(const device uchar* p, bool aligned16, uint align_ctrl) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) return uint4(wp[0], wp[1], wp[2], wp[3]);
        const uint rsh = 32u - sh;
        const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4];
        return uint4((a >> sh) | (b << rsh), (b >> sh) | (c << rsh),
                     (c >> sh) | (d << rsh), (d >> sh) | (e << rsh));
    }
    return m4_ld_u32x4_b(p, aligned16);
}

__attribute__((always_inline)) inline void m4_ld_w5(const device uchar* p, bool aligned16, uint align_ctrl,
                     thread uint& w0, thread uint& w1, thread uint& w2, thread uint& w3, thread uint& w4) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) { w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3]; w4 = wp[4]; }
        else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4], f = wp[5];
            w0 = (a >> sh) | (b << rsh); w1 = (b >> sh) | (c << rsh);
            w2 = (c >> sh) | (d << rsh); w3 = (d >> sh) | (e << rsh);
            w4 = (e >> sh) | (f << rsh);
        }
        return;
    }
    w0 = m4_ld_u32_b(p +  0u, aligned16); w1 = m4_ld_u32_b(p +  4u, aligned16);
    w2 = m4_ld_u32_b(p +  8u, aligned16); w3 = m4_ld_u32_b(p + 12u, aligned16);
    w4 = m4_ld_u32_b(p + 16u, aligned16);
}

__attribute__((always_inline)) inline void m4_ld_w6(const device uchar* p, bool aligned16, uint align_ctrl,
                     thread uint2& p0, thread uint2& p1, thread uint2& p2) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) { p0 = uint2(wp[0], wp[1]); p1 = uint2(wp[2], wp[3]); p2 = uint2(wp[4], wp[5]); }
        else {
            const uint rsh = 32u - sh;
            const uint a = wp[0], b = wp[1], c = wp[2], d = wp[3], e = wp[4], f = wp[5], g = wp[6];
            p0 = uint2((a >> sh) | (b << rsh), (b >> sh) | (c << rsh));
            p1 = uint2((c >> sh) | (d << rsh), (d >> sh) | (e << rsh));
            p2 = uint2((e >> sh) | (f << rsh), (f >> sh) | (g << rsh));
        }
        return;
    }
    p0 = m4_ld_u32x2_b(p +  0u, aligned16);
    p1 = m4_ld_u32x2_b(p +  8u, aligned16);
    p2 = m4_ld_u32x2_b(p + 16u, aligned16);
}

__attribute__((always_inline)) inline void m4_ld_w8(const device uchar* p, bool aligned16, uint align_ctrl,
                     thread uint4& u0, thread uint4& u1) {
    if (align_ctrl != 0u) {
        const device uint* wp = (const device uint*)p;
        const uint sh = (align_ctrl & 3u) << 3u;
        if (sh == 0u) { u0 = uint4(wp[0], wp[1], wp[2], wp[3]); u1 = uint4(wp[4], wp[5], wp[6], wp[7]); }
        else {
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
    u0 = m4_ld_u32x4_b(p +  0u, aligned16);
    u1 = m4_ld_u32x4_b(p + 16u, aligned16);
}

// Dequantizes 32 contiguous weights at element offset `k_b` (multiple of 32) into threadgroup half4[8].
// Every 32-element block lies within a single group for gs in {32, 64, 128} and is an exact integer
// multiple of 4 bytes for bits in {3, 4, 5, 6, 8, 16}. All `code` branches constant-fold at specialization.
__attribute__((always_inline)) inline void m4_dequant_w32_scheme(
    const device uchar* row_w,
    const device uchar* row_s,
    const device uchar* row_b,
    threadgroup half4*  sb_dst,
    uint                k_b,
    uint                K,
    uint                code,
    bool                aligned16,
    bool                gn_ok,
    uint                align_ctrl = 0u
) {
    if (!gn_ok || k_b >= K) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
        return;
    }
    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_BF16) {
        if (k_b + 32u <= K) {
            const device uchar* p = row_w + ulong(k_b) * 2ul;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const uint4 v = m4_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
                sb_dst[i * 2u + 0u] = clamp_f16x4(float4(
                    as_type<float>(v.x << 16u), as_type<float>(v.x & 0xFFFF0000u),
                    as_type<float>(v.y << 16u), as_type<float>(v.y & 0xFFFF0000u)));
                sb_dst[i * 2u + 1u] = clamp_f16x4(float4(
                    as_type<float>(v.z << 16u), as_type<float>(v.z & 0xFFFF0000u),
                    as_type<float>(v.w << 16u), as_type<float>(v.w & 0xFFFF0000u)));
            }
        } else {
            const device uchar* rw_raw = row_w + (align_ctrl & 3u);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const uint b0 = k_b + i * 4u;
                sb_dst[i] = half4(
                    (b0 + 0u < K) ? clamp_f16(bf16_to_f32(m4_ld_u16_b(rw_raw + ulong(b0 + 0u) * 2ul))) : half(0.0h),
                    (b0 + 1u < K) ? clamp_f16(bf16_to_f32(m4_ld_u16_b(rw_raw + ulong(b0 + 1u) * 2ul))) : half(0.0h),
                    (b0 + 2u < K) ? clamp_f16(bf16_to_f32(m4_ld_u16_b(rw_raw + ulong(b0 + 2u) * 2ul))) : half(0.0h),
                    (b0 + 3u < K) ? clamp_f16(bf16_to_f32(m4_ld_u16_b(rw_raw + ulong(b0 + 3u) * 2ul))) : half(0.0h));
            }
        }
        return;
    }
    if (bc == QSCHEME_BITS_F16) {
        if (k_b + 32u <= K) {
            const device uchar* p = row_w + ulong(k_b) * 2ul;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const uint4 v = m4_ld_w4(p + ulong(i) * 16ul, aligned16, align_ctrl);
                sb_dst[i * 2u + 0u] = as_type<half4>(v.xy);
                sb_dst[i * 2u + 1u] = as_type<half4>(v.zw);
            }
        } else {
            const device uchar* rw_raw = row_w + (align_ctrl & 3u);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const uint b0 = k_b + i * 4u;
                sb_dst[i] = half4(
                    (b0 + 0u < K) ? as_type<half>(m4_ld_u16_b(rw_raw + ulong(b0 + 0u) * 2ul)) : half(0.0h),
                    (b0 + 1u < K) ? as_type<half>(m4_ld_u16_b(rw_raw + ulong(b0 + 1u) * 2ul)) : half(0.0h),
                    (b0 + 2u < K) ? as_type<half>(m4_ld_u16_b(rw_raw + ulong(b0 + 2u) * 2ul)) : half(0.0h),
                    (b0 + 3u < K) ? as_type<half>(m4_ld_u16_b(rw_raw + ulong(b0 + 3u) * 2ul)) : half(0.0h));
            }
        }
        return;
    }

    // Affine quantized: fast zero-alloca bitwise half2 dequant (0x64006400u) for Q3/Q4/Q5/Q6;
    // FP32 fma for Q8 so tiny Q8 scales never lose FP16 subnormal precision.
    const uint gi = qscheme_group_idx(k_b, code);
    const float scf = bf16_to_f32(m4_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bif = bf16_to_f32(m4_ld_u16_b(row_b + ulong(gi) * 2ul));

    if (bc == QSCHEME_BITS_Q4) {
        const uint4 uq = m4_ld_w4(row_w + (ulong(k_b) >> 1u), aligned16, align_ctrl);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        #define M4_Q4_8(U, D) do { \
            const uint _u = (U); \
            const half2 _h0 = fma(as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 _h1 = fma(as_type<half2>(((_u >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 _h2 = fma(as_type<half2>(((_u >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 _h3 = fma(as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            (D)[0] = half4(_h0.x, _h1.x, _h2.x, _h3.x); \
            (D)[1] = half4(_h0.y, _h1.y, _h2.y, _h3.y); \
        } while (0)
        M4_Q4_8(uq.x, sb_dst + 0u);
        M4_Q4_8(uq.y, sb_dst + 2u);
        M4_Q4_8(uq.z, sb_dst + 4u);
        M4_Q4_8(uq.w, sb_dst + 6u);
        #undef M4_Q4_8
    } else if (bc == QSCHEME_BITS_Q8) {
        uint4 u0, u1;
        m4_ld_w8(row_w + ulong(k_b), aligned16, align_ctrl, u0, u1);
        const float4 sc4 = float4(scf), bi4 = float4(bif);
        sb_dst[0] = half4(fma(float4(as_type<uchar4>(u0.x)), sc4, bi4));
        sb_dst[1] = half4(fma(float4(as_type<uchar4>(u0.y)), sc4, bi4));
        sb_dst[2] = half4(fma(float4(as_type<uchar4>(u0.z)), sc4, bi4));
        sb_dst[3] = half4(fma(float4(as_type<uchar4>(u0.w)), sc4, bi4));
        sb_dst[4] = half4(fma(float4(as_type<uchar4>(u1.x)), sc4, bi4));
        sb_dst[5] = half4(fma(float4(as_type<uchar4>(u1.y)), sc4, bi4));
        sb_dst[6] = half4(fma(float4(as_type<uchar4>(u1.z)), sc4, bi4));
        sb_dst[7] = half4(fma(float4(as_type<uchar4>(u1.w)), sc4, bi4));
    } else if (bc == QSCHEME_BITS_Q6) {
        uint2 p0, p1, p2;
        m4_ld_w6(row_w + ((ulong(k_b) * 6ul) >> 3u), aligned16, align_ctrl, p0, p1, p2);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        #define M4_Q6_8(LO, HI, D) do { \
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
        M4_Q6_8(p0.x, p0.y & 0xFFFFu, sb_dst + 0u);
        M4_Q6_8((p0.y >> 16u) | (p1.x << 16u), p1.x >> 16u, sb_dst + 2u);
        M4_Q6_8(p1.y, p2.x & 0xFFFFu, sb_dst + 4u);
        M4_Q6_8((p2.x >> 16u) | (p2.y << 16u), p2.y >> 16u, sb_dst + 6u);
        #undef M4_Q6_8
    } else if (bc == QSCHEME_BITS_Q5) {
        uint w0, w1, w2, w3, w4;
        m4_ld_w5(row_w + ((ulong(k_b) * 5ul) >> 3u), aligned16, align_ctrl, w0, w1, w2, w3, w4);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        #define M4_Q5_8(LO, HI, D) do { \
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
        M4_Q5_8(w0, w1 & 0xFFu, sb_dst + 0u);
        M4_Q5_8((w1 >> 8u) | (w2 << 24u), (w2 >> 8u) & 0xFFu, sb_dst + 2u);
        M4_Q5_8((w2 >> 16u) | (w3 << 16u), (w3 >> 16u) & 0xFFu, sb_dst + 4u);
        M4_Q5_8((w3 >> 24u) | (w4 << 8u), w4 >> 24u, sb_dst + 6u);
        #undef M4_Q5_8
    } else { // QSCHEME_BITS_Q3
        uint w0, w1, w2;
        m4_ld_w3(row_w + ((ulong(k_b) * 3ul) >> 3u), aligned16, align_ctrl, w0, w1, w2);
        const half2 sc2 = half2(half(scf)), bi2 = half2(half(bif));
        #define M4_Q3_8(V, D) do { \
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
        M4_Q3_8(w0, sb_dst + 0u);
        M4_Q3_8((w0 >> 24u) | (w1 << 8u), sb_dst + 2u);
        M4_Q3_8((w1 >> 16u) | (w2 << 16u), sb_dst + 4u);
        M4_Q3_8(w2 >> 8u, sb_dst + 6u);
        #undef M4_Q3_8
    }
}

// ============================================================================
// qmm_dyn_tiled_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes, 4 simdgroups)
//    Dynamic-quant tiled linear prefill (FC_QUANT_SCHEME lane 0, FC_Q4_ALIGNED16).
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_dyn_tiled_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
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
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const bool a16 = is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16;
    const ulong rb = qscheme_row_bytes(p.K, FC_M4_QS0);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_M4_QS0);

    threadgroup half sA[64][64];
    threadgroup half sB[64][64];

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong row_idx = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* row_w = W + row_idx * rb;
    const device uchar* row_s = S + row_idx * sb;
    const device uchar* row_b = B + row_idx * sb;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 64>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint align_ctrl = (p.add_residual >> 1u) & 7u;
    const bool do_add     = (p.add_residual & 1u) != 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + c_blk, p.K, FC_M4_QS0, a16, gn_ok, align_ctrl);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                const ulong off = ulong(gm) * p.N + gn;
                const float v = cT[i];
                Y[off] = do_add ? (Y[off] + v) : v;
            }
        }
    }
}

// ============================================================================
// qmm_dyn_swiglu_f16x_m4 (BM=64, BN=32, BK=64, 16,384 bytes, 4 simdgroups)
//    Dynamic-quant fused gate/up + SwiGLU (FC_M4_QS0 = gate, FC_M4_QS1 = up).
//    Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_dyn_swiglu_f16x_m4(
    const device uchar*  Wg    [[buffer(0)]],
    const device uchar*  Sg    [[buffer(1)]],
    const device uchar*  Bg    [[buffer(2)]],
    const device uchar*  Wu    [[buffer(3)]],
    const device uchar*  Su    [[buffer(4)]],
    const device uchar*  Bu    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device half*         Y     [[buffer(7)]],
    constant QmmParams&  p     [[buffer(8)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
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
    const uint n0 = n_tile * 32u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const bool a16 = is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16;

    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];

    const uint ar    = tid >> 1;
    const uint ah    = tid & 1u;
    const uint ac    = ah * 32u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * p.K;

    const bool is_u  = (tid >= 64u);
    const uint btid  = tid & 63u;
    const uint br    = btid >> 1;
    const uint bh    = btid & 1u;
    const uint bc    = bh * 32u;
    const uint gn_ld = n0 + br;
    const bool gn_ok = gn_ld < p.N;

    const ulong rb_g = qscheme_row_bytes(p.K, FC_M4_QS0);
    const ulong sb_g = qscheme_scale_row_bytes(p.K, FC_M4_QS0);
    const ulong rb_u = qscheme_row_bytes(p.K, FC_M4_QS1);
    const ulong sb_u = qscheme_scale_row_bytes(p.K, FC_M4_QS1);
    const ulong row_idx = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* row_w = is_u ? (Wu + row_idx * rb_u) : (Wg + row_idx * rb_g);
    const device uchar* row_s = is_u ? (Su + row_idx * sb_u) : (Sg + row_idx * sb_g);
    const device uchar* row_b = is_u ? (Bu + row_idx * sb_u) : (Bg + row_idx * sb_g);

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[br][bc] : &sBg[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 64, 64>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 64, 32>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + ac, p.K, gm_ok);
        if (is_u) {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.K, FC_M4_QS1, a16, gn_ok);
        } else {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.K, FC_M4_QS0, a16, gn_ok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                Y[ulong(gm) * p.N + gn] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// qmm_dyn_tiled_lmhead_max_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes)
//    Dynamic-quant LM head fused with per-64-column-tile row argmax.
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_dyn_tiled_lmhead_max_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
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
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const bool a16 = is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16;
    const ulong rb = qscheme_row_bytes(p.K, FC_M4_QS0);
    const ulong sb = qscheme_scale_row_bytes(p.K, FC_M4_QS0);

    threadgroup uint4 sMem[1024];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 64u * 64u;

    const uint r_loc = tid >> 1;
    const uint h_idx = tid & 1u;
    const uint c_blk = h_idx * 32u;

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong row_idx = ulong(gn_ok ? gn_ld : 0u);
    const device uchar* row_w = W + row_idx * rb;
    const device uchar* row_s = S + row_idx * sb;
    const device uchar* row_b = B + row_idx * sb;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(sA + r_loc * 64u + c_blk);
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + r_loc * 64u + c_blk);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(sA, extents<int32_t, 64, 64>());
    tB_t tB(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + c_blk, p.K, FC_M4_QS0, a16, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tO_t = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>;
    tO_t tO((threadgroup float*)sMem, extents<int32_t, 64, 64>());
    cT.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut = (threadgroup float*)sMem;
    const uint gm = m0 + r_loc;
    float bv = -INFINITY;
    uint  bi = 0u;
    if (gm < p.M) {
        const uint col_base = h_idx * 32u;
        threadgroup float* row_ptr = sOut + r_loc * 64u + col_base;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            const uint gn = n0 + col_base + c;
            if (gn < p.N) {
                const float v = row_ptr[c];
                if (is_finite_f32(v) && (v > bv || (v == bv && gn < bi))) {
                    bv = v;
                    bi = gn;
                }
            }
        }
    }
    const float ov = simd_shuffle_xor(bv, 1);
    const uint  oi = simd_shuffle_xor(bi, 1);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
    }
    if (h_idx == 0u && gm < p.M) {
        parts[ulong(gm) * n_tg.x + n_tile] = ArgmaxOut{bi, bv};
    }
}

// ============================================================================
// Routed + Shared MoE Prefill Metal 4.0 NAX Kernels (drop-in for tfc_moe_{gut,dnt,gut64,dnt64})
//   - m4_moe_gut64: BM=64, BN=32, BK=64 (16,384 B TG mem)  Grid: (I/32, n_items, 1), TG: (128, 1, 1)
//   - m4_moe_dnt64: BM=64, BN=64, BK=64 (16,640 B TG mem)  Grid: (D/64, n_items, 1), TG: (128, 1, 1)
//   - m4_moe_gut32: BM=32, BN=64, BK=32 (10,240 B TG mem)  Grid: (I/64, n_items, 1), TG: (128, 1, 1)
//   - m4_moe_dnt32: BM=32, BN=128, BK=32 (10,368 B TG mem) Grid: (D/128, n_items, 1), TG: (128, 1, 1)
// ============================================================================

kernel void m4_moe_gut64(
    const device uchar* WG  [[buffer(0)]],  const device uchar* SG  [[buffer(1)]],  const device uchar* BG  [[buffer(2)]],
    const device uchar* WU  [[buffer(3)]],  const device uchar* SU  [[buffer(4)]],  const device uchar* BU  [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]],  const device uchar* SSG [[buffer(7)]],  const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]],  const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half*  X      [[buffer(12)]],
    const device uint*  SORTED [[buffer(13)]],
    const device uint4* ITEMS  [[buffer(14)]],
    const device uint*  NIT    [[buffer(15)]],
    device half*        MID    [[buffer(16)]],
    constant M4MoeRt&   rt     [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    if (cnt == 0u) return;

    const uint KD = FC_M4_MOE_D, N = FC_M4_MOE_I, E = FC_M4_MOE_E, KT = FC_M4_MOE_K;
    const bool a16 = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const bool sh = (e >= E);

    const ulong rb_g  = qscheme_row_bytes(KD, FC_M4_QS0), sb_g  = qscheme_scale_row_bytes(KD, FC_M4_QS0);
    const ulong rb_u  = qscheme_row_bytes(KD, FC_M4_QS1), sb_u  = qscheme_scale_row_bytes(KD, FC_M4_QS1);
    const ulong rb_sg = qscheme_row_bytes(KD, FC_M4_QS2), sb_sg = qscheme_scale_row_bytes(KD, FC_M4_QS2);
    const ulong rb_su = qscheme_row_bytes(KD, FC_M4_QS3), sb_su = qscheme_scale_row_bytes(KD, FC_M4_QS3);

    const device uchar* W_G = sh ? WSG : (WG + ulong(e) * (ulong(N) * rb_g));
    const device uchar* S_G = sh ? SSG : (SG + ulong(e) * (ulong(N) * sb_g));
    const device uchar* B_G = sh ? BSG : (BG + ulong(e) * (ulong(N) * sb_g));
    const device uchar* W_U = sh ? WSU : (WU + ulong(e) * (ulong(N) * rb_u));
    const device uchar* S_U = sh ? SSU : (SU + ulong(e) * (ulong(N) * sb_u));
    const device uchar* B_U = sh ? BSU : (BU + ulong(e) * (ulong(N) * sb_u));

    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];

    const uint ar = tid >> 1u;
    const uint ah = tid & 1u;
    const uint ac = ah * 32u;
    const bool aok = (ar < cnt);
    const uint S_tot = rt.M * KT;
    uint arow = 0u;
    if (aok) {
        const uint sl = sh ? (p0 + ar) : SORTED[p0 + ar];
        arow = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
    }
    const device half* x_base = X + ulong(arow) * KD;

    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u;
    const uint br   = btid >> 1u;
    const uint bh   = btid & 1u;
    const uint bc   = bh * 32u;
    const ulong wrow = ulong(tgid.x) * 32ul + br;
    const ulong row_rb = sh ? (is_u ? rb_su : rb_sg) : (is_u ? rb_u : rb_g);
    const ulong row_sb = sh ? (is_u ? sb_su : sb_sg) : (is_u ? sb_u : sb_g);
    const device uchar* row_w = (is_u ? W_U : W_G) + wrow * row_rb;
    const device uchar* row_s = (is_u ? S_U : S_G) + wrow * row_sb;
    const device uchar* row_b = (is_u ? B_U : B_G) + wrow * row_sb;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[br][bc] : &sBg[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 64, 64>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 64, 32>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + ac, KD, aok);
        if (sh) {
            if (is_u) m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, KD, FC_M4_QS3, a16, true);
            else      m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, KD, FC_M4_QS2, a16, true);
        } else {
            if (is_u) m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, KD, FC_M4_QS1, a16, true);
            else      m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, KD, FC_M4_QS0, a16, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    const uint n0 = tgid.x * 32u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < cnt) {
                MID[ulong(p0 + lm) * N + n0 + ln] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

kernel void m4_moe_dnt64(
    const device uchar* WD  [[buffer(0)]], const device uchar* SD  [[buffer(1)]], const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half*  MID    [[buffer(6)]],
    const device uint*  SORTED [[buffer(7)]],
    const device uint4* ITEMS  [[buffer(8)]],
    const device uint*  NIT    [[buffer(9)]],
    device half*        SO     [[buffer(10)]],
    constant M4MoeRt&   rt     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    (void)rt;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    if (cnt == 0u) return;

    const uint KD = FC_M4_MOE_I, N = FC_M4_MOE_D, E = FC_M4_MOE_E;
    const bool a16 = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const bool sh = (e >= E);

    const ulong rb_d  = qscheme_row_bytes(KD, FC_M4_QS0), sb_d  = qscheme_scale_row_bytes(KD, FC_M4_QS0);
    const ulong rb_sd = qscheme_row_bytes(KD, FC_M4_QS1), sb_sd = qscheme_scale_row_bytes(KD, FC_M4_QS1);

    const device uchar* W_ = sh ? WSD : (WD + ulong(e) * (ulong(N) * rb_d));
    const device uchar* S_ = sh ? SSD : (SD + ulong(e) * (ulong(N) * sb_d));
    const device uchar* B_ = sh ? BSD : (BD + ulong(e) * (ulong(N) * sb_d));

    threadgroup half sA[64][64];
    threadgroup half sB[64][64];
    threadgroup uint sSlot[64];

    if (tid < 64u) {
        sSlot[tid] = (tid < cnt) ? (sh ? (p0 + tid) : SORTED[p0 + tid]) : 0u;
    }

    const uint r_loc = tid >> 1u;
    const uint h_idx = tid & 1u;
    const uint c_blk = h_idx * 32u;
    const bool aok = (r_loc < cnt);
    const device half* x_base = MID + ulong(aok ? (p0 + r_loc) : p0) * KD;

    const ulong wrow = ulong(tgid.x) * 64ul + r_loc;
    const ulong row_rb = sh ? rb_sd : rb_d;
    const ulong row_sb = sh ? sb_sd : sb_d;
    const device uchar* row_w = W_ + wrow * row_rb;
    const device uchar* row_s = S_ + wrow * row_sb;
    const device uchar* row_b = B_ + wrow * row_sb;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 64>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, KD, aok);
        if (sh) {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + c_blk, KD, FC_M4_QS1, a16, true);
        } else {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + c_blk, KD, FC_M4_QS0, a16, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    const uint n0 = tgid.x * 64u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < cnt) {
                SO[ulong(sSlot[lm]) * N + n0 + ln] = clamp_f16(cT[i]);
            }
        }
    }
}

kernel void m4_moe_gut32(
    const device uchar* WG  [[buffer(0)]],  const device uchar* SG  [[buffer(1)]],  const device uchar* BG  [[buffer(2)]],
    const device uchar* WU  [[buffer(3)]],  const device uchar* SU  [[buffer(4)]],  const device uchar* BU  [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]],  const device uchar* SSG [[buffer(7)]],  const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]],  const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half*  X      [[buffer(12)]],
    const device uint*  SORTED [[buffer(13)]],
    const device uint4* ITEMS  [[buffer(14)]],
    const device uint*  NIT    [[buffer(15)]],
    device half*        MID    [[buffer(16)]],
    constant M4MoeRt&   rt     [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    if (cnt == 0u) return;

    const uint KD = FC_M4_MOE_D, N = FC_M4_MOE_I, E = FC_M4_MOE_E, KT = FC_M4_MOE_K;
    const bool a16 = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const bool sh = (e >= E);

    const ulong rb_g  = qscheme_row_bytes(KD, FC_M4_QS0), sb_g  = qscheme_scale_row_bytes(KD, FC_M4_QS0);
    const ulong rb_u  = qscheme_row_bytes(KD, FC_M4_QS1), sb_u  = qscheme_scale_row_bytes(KD, FC_M4_QS1);
    const ulong rb_sg = qscheme_row_bytes(KD, FC_M4_QS2), sb_sg = qscheme_scale_row_bytes(KD, FC_M4_QS2);
    const ulong rb_su = qscheme_row_bytes(KD, FC_M4_QS3), sb_su = qscheme_scale_row_bytes(KD, FC_M4_QS3);

    const device uchar* W_G = sh ? WSG : (WG + ulong(e) * (ulong(N) * rb_g));
    const device uchar* S_G = sh ? SSG : (SG + ulong(e) * (ulong(N) * sb_g));
    const device uchar* B_G = sh ? BSG : (BG + ulong(e) * (ulong(N) * sb_g));
    const device uchar* W_U = sh ? WSU : (WU + ulong(e) * (ulong(N) * rb_u));
    const device uchar* S_U = sh ? SSU : (SU + ulong(e) * (ulong(N) * sb_u));
    const device uchar* B_U = sh ? BSU : (BU + ulong(e) * (ulong(N) * sb_u));

    threadgroup half sA[32][32];
    threadgroup half sBg[64][32];
    threadgroup half sBu[64][32];

    const uint ar = tid >> 2u;         // 0..31
    const uint ac = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const bool aok = (ar < cnt);
    const uint S_tot = rt.M * KT;
    uint arow = 0u;
    if (aok) {
        const uint sl = sh ? (p0 + ar) : SORTED[p0 + ar];
        arow = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
    }
    const device half* ap = X + ulong(arow) * KD + ac;

    const bool is_u = (tid >= 64u);
    const uint b_loc = tid & 63u;      // 0..63
    const uint n0 = tgid.x * 64u;
    const ulong wrow = ulong(n0 + b_loc);
    const ulong row_rb = sh ? (is_u ? rb_su : rb_sg) : (is_u ? rb_u : rb_g);
    const ulong row_sb = sh ? (is_u ? sb_su : sb_sg) : (is_u ? sb_u : sb_g);
    const device uchar* row_w = (is_u ? W_U : W_G) + wrow * row_rb;
    const device uchar* row_s = (is_u ? S_U : S_G) + wrow * row_sb;
    const device uchar* row_b = (is_u ? B_U : B_G) + wrow * row_sb;

    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[b_loc][0] : &sBg[b_loc][0]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 32, 32>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 32, 64>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < KD; k0 += 32u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
        if (sh) {
            if (is_u) m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS3, a16, true);
            else      m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS2, a16, true);
        } else {
            if (is_u) m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS1, a16, true);
            else      m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS0, a16, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < cnt) {
                MID[ulong(p0 + lm) * N + n0 + ln] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

kernel void m4_moe_dnt32(
    const device uchar* WD  [[buffer(0)]], const device uchar* SD  [[buffer(1)]], const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half*  MID    [[buffer(6)]],
    const device uint*  SORTED [[buffer(7)]],
    const device uint4* ITEMS  [[buffer(8)]],
    const device uint*  NIT    [[buffer(9)]],
    device half*        SO     [[buffer(10)]],
    constant M4MoeRt&   rt     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    (void)rt;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    if (cnt == 0u) return;

    const uint KD = FC_M4_MOE_I, N = FC_M4_MOE_D, E = FC_M4_MOE_E;
    const bool a16 = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const bool sh = (e >= E);

    const ulong rb_d  = qscheme_row_bytes(KD, FC_M4_QS0), sb_d  = qscheme_scale_row_bytes(KD, FC_M4_QS0);
    const ulong rb_sd = qscheme_row_bytes(KD, FC_M4_QS1), sb_sd = qscheme_scale_row_bytes(KD, FC_M4_QS1);

    const device uchar* W_ = sh ? WSD : (WD + ulong(e) * (ulong(N) * rb_d));
    const device uchar* S_ = sh ? SSD : (SD + ulong(e) * (ulong(N) * sb_d));
    const device uchar* B_ = sh ? BSD : (BD + ulong(e) * (ulong(N) * sb_d));

    threadgroup half sA[32][32];
    threadgroup half sB0[64][32];
    threadgroup half sB1[64][32];
    threadgroup uint sSlot[32];

    if (tid < 32u) {
        sSlot[tid] = (tid < cnt) ? (sh ? (p0 + tid) : SORTED[p0 + tid]) : 0u;
    }

    const uint ar = tid >> 2u;         // 0..31
    const uint ac = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const bool aok = (ar < cnt);
    const device half* ap = MID + ulong(aok ? (p0 + ar) : p0) * KD + ac;

    const uint n0 = tgid.x * 128u;
    const bool hi_half = (tid >= 64u);
    const uint b_loc = tid & 63u;
    const ulong wrow = ulong(n0 + tid);
    const ulong row_rb = sh ? rb_sd : rb_d;
    const ulong row_sb = sh ? sb_sd : sb_d;
    const device uchar* row_w = W_ + wrow * row_rb;
    const device uchar* row_s = S_ + wrow * row_sb;
    const device uchar* row_b = B_ + wrow * row_sb;

    threadgroup half4* sb_dst = (threadgroup half4*)(hi_half ? &sB1[b_loc][0] : &sB0[b_loc][0]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 32, 32>());
    tB_t tB0(&sB0[0][0], extents<int32_t, 32, 64>());
    tB_t tB1(&sB1[0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT0 = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto cT1 = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
        if (cT0.is_valid_element(i)) {
            cT0[i] = 0.0f;
            cT1[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < KD; k0 += 32u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
        if (sh) {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS1, a16, true);
        } else {
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0, KD, FC_M4_QS0, a16, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB0, cT0);
        op.run(tA, tB1, cT1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
        if (cT0.is_valid_element(i)) {
            auto idx = cT0.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < cnt) {
                const ulong dst_row = ulong(sSlot[lm]) * N + n0;
                SO[dst_row + ln]       = clamp_f16(cT0[i]);
                SO[dst_row + 64u + ln] = clamp_f16(cT1[i]);
            }
        }
    }
}

// ============================================================================
// Inkling-2 Dynamic-Quant Routed MoE Prefill Metal 4.0 NAX Kernels
//   Reuses FC_M4_QS0 (FC_QUANT_SCHEME = 0) and FC_M4_MOE_A16 (FC_ALIGNED16 = 1).
//   All four kernels use BM=32, BN=64, BK=64 (12,288 B TG mem, 128/128 active dequant threads):
//   - m4_ink_moe_w13_dyn / m4_ink_moe_w2_dyn:       per-expert loop (Grid: (ceil_div(N, 64), E, 1))
//   - m4_ink_moe_w13_dyn_wl / m4_ink_moe_w2_dyn_wl: flat worklist   (Grid: (ceil_div(N, 64), max_items, 1))
// ============================================================================

struct M4InkMoeParams {
    uint  M;
    uint  D;
    uint  I;
    uint  K_top;
    float gate_cap;
    float up_cap;
    uint  use_act_quant;
};

inline float m4_safe_tanh(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

inline void m4_load_f32_to_f16_16(
    const device float* x_base,
    threadgroup half4*  sa_dst,
    uint                k_off,
    uint                K,
    bool                aok
) {
    if (aok && k_off < K) {
        const device float* xp = x_base + k_off;
        if (k_off + 16u <= K) {
            const device float4* x4 = (const device float4*)xp;
            sa_dst[0] = clamp_f16x4(x4[0]);
            sa_dst[1] = clamp_f16x4(x4[1]);
            sa_dst[2] = clamp_f16x4(x4[2]);
            sa_dst[3] = clamp_f16x4(x4[3]);
        } else {
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint b0 = k_off + q * 4u;
                sa_dst[q] = half4(
                    (b0 + 0u < K) ? clamp_f16(xp[q * 4u + 0u]) : half(0.0h),
                    (b0 + 1u < K) ? clamp_f16(xp[q * 4u + 1u]) : half(0.0h),
                    (b0 + 2u < K) ? clamp_f16(xp[q * 4u + 2u]) : half(0.0h),
                    (b0 + 3u < K) ? clamp_f16(xp[q * 4u + 3u]) : half(0.0h));
            }
        }
    } else {
        sa_dst[0] = half4(0.0h);
        sa_dst[1] = half4(0.0h);
        sa_dst[2] = half4(0.0h);
        sa_dst[3] = half4(0.0h);
    }
}

kernel void m4_ink_moe_w13_dyn(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device float*    x_in         [[buffer(3)]],
    const device uint*     exp_count    [[buffer(4)]],
    const device uint*     exp_offset   [[buffer(5)]],
    const device uint*     sorted_slots [[buffer(6)]],
    device float*          mid_out      [[buffer(7)]],
    constant M4InkMoeParams& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    const uint e   = tgid.y;
    const uint cnt = exp_count[e];
    if (cnt == 0u) return;

    const uint n0   = tgid.x * 64u;
    const uint twoI = 2u * p.I;
    if (n0 >= twoI || p.D == 0u) return;

    const uint start = exp_offset[e];
    const bool a16   = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const ulong rb   = qscheme_row_bytes(p.D, FC_M4_QS0);
    const ulong sb   = qscheme_scale_row_bytes(p.D, FC_M4_QS0);
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    // 12,288 B shared arena: sA[32][64] (4,096 B) + sB[64][64] (8,192 B) during GEMM,
    // then reused as sOut[32][64] FP32 (8,192 B) for interleaved softcapped SwiGLU epilogue.
    threadgroup uint4 sMem[768];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 32u * 64u;
    threadgroup uint  s_slots[32];
    threadgroup uint  s_rows[32];

    const uint ar = tid >> 2u;         // 0..31
    const uint ac = (tid & 3u) * 16u;  // 0, 16, 32, 48
    const uint br = tid >> 1u;         // 0..63
    const uint bc = (tid & 1u) * 32u;  // 0 or 32
    const uint gn = n0 + br;
    const bool gn_ok = (gn < twoI);
    const ulong wrow = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + wrow * rb;
    const device uchar* row_s = es + wrow * sb;
    const device uchar* row_b = eb + wrow * sb;
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + br * 64u + bc);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(sA, extents<int32_t, 64, 32>());
    tB_t tB(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint base = 0u; base < cnt; base += 32u) {
        const uint tb = min(32u, cnt - base);
        if (tid < tb) {
            const uint sl = sorted_slots[start + base + tid];
            s_slots[tid] = sl;
            s_rows[tid]  = sl / p.K_top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        const bool aok = (ar < tb);
        const device float* x_base = x_in + ulong(aok ? s_rows[ar] : 0u) * p.D;
        threadgroup half4* sa_dst = (threadgroup half4*)(sA + ar * 64u + ac);

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            m4_load_f32_to_f16_16(x_base, sa_dst, k0 + ac, p.D, aok);
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.D, FC_M4_QS0, a16, gn_ok);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        using tO_t = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>;
        tO_t tO((threadgroup float*)sMem, extents<int32_t, 64, 32>());
        cT.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup float* sOut = (const threadgroup float*)sMem;
        const uint total_pairs = tb * 32u;
        const uint j_base = n0 >> 1u;
        for (uint pidx = tid; pidx < total_pairs; pidx += 128u) {
            const uint lm = pidx >> 5u;
            const uint lj = pidx & 31u;
            const uint j_glob = j_base + lj;
            if (j_glob < p.I) {
                const float g = sOut[lm * 64u + 2u * lj + 0u];
                const float u = sOut[lm * 64u + 2u * lj + 1u];
                mid_out[ulong(s_slots[lm]) * p.I + j_glob] =
                    (p.gate_cap * m4_safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
                  * (p.up_cap   * m4_safe_tanh(u / p.up_cap));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void m4_ink_moe_w2_dyn(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device float*    mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     exp_count    [[buffer(5)]],
    const device uint*     exp_offset   [[buffer(6)]],
    const device uint*     sorted_slots [[buffer(7)]],
    device float*          slot_out     [[buffer(8)]],
    constant M4InkMoeParams& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    const uint e   = tgid.y;
    const uint cnt = exp_count[e];
    if (cnt == 0u) return;

    const uint n0 = tgid.x * 64u;
    if (n0 >= p.D || p.I == 0u) return;

    const uint start = exp_offset[e];
    const bool a16   = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const ulong rb   = qscheme_row_bytes(p.I, FC_M4_QS0);
    const ulong sb   = qscheme_scale_row_bytes(p.I, FC_M4_QS0);
    const device uchar* ew = w2_w + ulong(e) * p.D * rb;
    const device uchar* es = w2_s + ulong(e) * p.D * sb;
    const device uchar* eb = w2_b + ulong(e) * p.D * sb;

    threadgroup half sA[32][64];
    threadgroup half sB[64][64];
    threadgroup uint s_slots[32];

    const uint ar = tid >> 2u;         // 0..31
    const uint ac = (tid & 3u) * 16u;  // 0, 16, 32, 48
    const uint br = tid >> 1u;         // 0..63
    const uint bc = (tid & 1u) * 32u;  // 0 or 32
    const uint gn = n0 + br;
    const bool gn_ok = (gn < p.D);
    const ulong wrow = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + wrow * rb;
    const device uchar* row_s = es + wrow * sb;
    const device uchar* row_b = eb + wrow * sb;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 32>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint base = 0u; base < cnt; base += 32u) {
        const uint tb = min(32u, cnt - base);
        if (tid < tb) s_slots[tid] = sorted_slots[start + base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        const bool aok = (ar < tb);
        const device float* m_base = mid_in + ulong(aok ? s_slots[ar] : 0u) * p.I;
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);

        for (uint k0 = 0u; k0 < p.I; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            m4_load_f32_to_f16_16(m_base, sa_dst, k0 + ac, p.I, aok);
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.I, FC_M4_QS0, a16, gn_ok);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn_out = n0 + uint(idx[0]);
                const uint lm = uint(idx[1]);
                if (lm < tb && gn_out < p.D) {
                    const uint sl = s_slots[lm];
                    slot_out[ulong(sl) * p.D + gn_out] = cT[i] * top_w[sl];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// BM={16,32}, BN=64, BK=64 Metal 4.0 NAX MoE W13 prefill (12 KiB TG mem, skips half MMA when tb <= 16!).
// Grid: (ceil_div(2*I, 64), max_items, 1), TG: (128, 1, 1)
kernel void m4_ink_moe_w13_dyn_wl(
    const device uchar*    w13_w        [[buffer(0)]],
    const device uchar*    w13_s        [[buffer(1)]],
    const device uchar*    w13_b        [[buffer(2)]],
    const device half*     x_in         [[buffer(3)]],
    const device uint*     sorted_slots [[buffer(4)]],
    const device uint4*    items        [[buffer(5)]],
    const device uint*     n_items      [[buffer(6)]],
    device half*           mid_out      [[buffer(7)]],
    constant M4InkMoeParams& p          [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0   = tgid.x * 64u;
    const uint twoI = 2u * p.I;
    if (n0 >= twoI || p.D == 0u) return;

    const bool a16   = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const ulong rb   = qscheme_row_bytes(p.D, FC_M4_QS0);
    const ulong sb   = qscheme_scale_row_bytes(p.D, FC_M4_QS0);
    const device uchar* ew = w13_w + ulong(e) * twoI * rb;
    const device uchar* es = w13_s + ulong(e) * twoI * sb;
    const device uchar* eb = w13_b + ulong(e) * twoI * sb;

    threadgroup uint4 sMem[768]; // 12 KiB: sA[32][64] (4 KiB) + sB[64][64] (8 KiB), reused as sOut[32][64] FP32 (8 KiB)
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 32u * 64u;
    threadgroup uint  s_slots[32];
    threadgroup uint  s_rows[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_rows[tid]  = sl / p.K_top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar  = tid >> 2u;
    const uint ac  = (tid & 3u) * 16u;
    const bool aok = (ar < tb);
    const device half* x_base = x_in + ulong(aok ? s_rows[ar] : 0u) * p.D + ac;
    threadgroup uint4* sa_dst = (threadgroup uint4*)(sA + ar * 64u + ac);

    const uint br    = tid >> 1u;
    const uint bc    = (tid & 1u) * 32u;
    const uint gn    = n0 + br;
    const bool gn_ok = (gn < twoI);
    const ulong wrow = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + wrow * rb;
    const device uchar* row_s = es + wrow * sb;
    const device uchar* row_b = eb + wrow * sb;
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + br * 64u + bc);

    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tB_t tB(sB, extents<int32_t, 64, 64>());
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;

    if (tb <= 16u) {
        using tA16_t = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>;
        tA16_t tA(sA, extents<int32_t, 64, 16>());
        constexpr auto desc = matmul2d_descriptor(
            16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.get_destination_cooperative_tensor<tA16_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ar < 16u) {
                if (aok && (k0 + ac) < p.D) {
                    const device uint4* xp = (const device uint4*)(x_base + k0);
                    sa_dst[0] = xp[0]; sa_dst[1] = xp[1];
                } else {
                    sa_dst[0] = uint4(0u); sa_dst[1] = uint4(0u);
                }
            }
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.D, FC_M4_QS0, a16, gn_ok, align_ctrl);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        using tO16_t = tensor<threadgroup float, extents<int32_t, 64, 16>, tensor_inline>;
        tO16_t tO((threadgroup float*)sMem, extents<int32_t, 64, 16>());
        cT.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        using tA32_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
        tA32_t tA(sA, extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(
            32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.get_destination_cooperative_tensor<tA32_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (aok && (k0 + ac) < p.D) {
                const device uint4* xp = (const device uint4*)(x_base + k0);
                sa_dst[0] = xp[0]; sa_dst[1] = xp[1];
            } else {
                sa_dst[0] = uint4(0u); sa_dst[1] = uint4(0u);
            }
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.D, FC_M4_QS0, a16, gn_ok, align_ctrl);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        using tO32_t = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>;
        tO32_t tO((threadgroup float*)sMem, extents<int32_t, 64, 32>());
        cT.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const threadgroup float* sOut = (const threadgroup float*)sMem;
    const uint total_pairs = tb * 32u;
    const uint j_base = n0 >> 1u;
    for (uint pidx = tid; pidx < total_pairs; pidx += 128u) {
        const uint lm = pidx >> 5u;
        const uint lj = pidx & 31u;
        const uint j_glob = j_base + lj;
        if (j_glob < p.I) {
            const float g = sOut[lm * 64u + 2u * lj + 0u];
            const float u = sOut[lm * 64u + 2u * lj + 1u];
            mid_out[ulong(s_slots[lm]) * p.I + j_glob] = half(
                (p.gate_cap * m4_safe_tanh(g / p.gate_cap)) * sigmoid_f32(g)
              * (p.up_cap   * m4_safe_tanh(u / p.up_cap)));
        }
    }
}

// BM={16,32}, BN=64, BK=64 Metal 4.0 NAX MoE W2 prefill (12 KiB TG mem, skips half MMA when tb <= 16!).
// Grid: (ceil_div(D, 64), max_items, 1), TG: (128, 1, 1)
kernel void m4_ink_moe_w2_dyn_wl(
    const device uchar*    w2_w         [[buffer(0)]],
    const device uchar*    w2_s         [[buffer(1)]],
    const device uchar*    w2_b         [[buffer(2)]],
    const device half*     mid_in       [[buffer(3)]],
    const device float*    top_w        [[buffer(4)]],
    const device uint*     sorted_slots [[buffer(5)]],
    const device uint4*    items        [[buffer(6)]],
    const device uint*     n_items      [[buffer(7)]],
    device half*           slot_out     [[buffer(8)]],
    constant M4InkMoeParams& p          [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= n_items[0]) return;
    const uint4 item = items[tgid.y];
    const uint e     = item.x;
    const uint start = item.y;
    const uint tb    = item.z;
    if (tb == 0u) return;

    const uint n0 = tgid.x * 64u;
    if (n0 >= p.D || p.I == 0u) return;

    const bool a16   = is_function_constant_defined(FC_M4_MOE_A16) && FC_M4_MOE_A16;
    const ulong rb   = qscheme_row_bytes(p.I, FC_M4_QS0);
    const ulong sb   = qscheme_scale_row_bytes(p.I, FC_M4_QS0);
    const device uchar* ew = w2_w + ulong(e) * p.D * rb;
    const device uchar* es = w2_s + ulong(e) * p.D * sb;
    const device uchar* eb = w2_b + ulong(e) * p.D * sb;

    threadgroup half  sA[32][64];
    threadgroup half  sB[64][64];
    threadgroup uint  s_slots[32];
    threadgroup float s_tw[32];

    if (tid < tb) {
        const uint sl = sorted_slots[start + tid];
        s_slots[tid] = sl;
        s_tw[tid]    = top_w[sl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ar  = tid >> 2u;
    const uint ac  = (tid & 3u) * 16u;
    const bool aok = (ar < tb);
    const device half* m_base = mid_in + ulong(aok ? s_slots[ar] : 0u) * p.I + ac;
    threadgroup uint4* sa_dst = (threadgroup uint4*)(&sA[ar][ac]);

    const uint br    = tid >> 1u;
    const uint bc    = (tid & 1u) * 32u;
    const uint gn    = n0 + br;
    const bool gn_ok = (gn < p.D);
    const ulong wrow = ulong(gn_ok ? gn : 0u);
    const device uchar* row_w = ew + wrow * rb;
    const device uchar* row_s = es + wrow * sb;
    const device uchar* row_b = eb + wrow * sb;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bc]);

    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());
    const uint align_ctrl = (p.use_act_quant >> 1u) & 7u;

    if (tb <= 16u) {
        using tA16_t = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>;
        tA16_t tA(&sA[0][0], extents<int32_t, 64, 16>());
        constexpr auto desc = matmul2d_descriptor(
            16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.get_destination_cooperative_tensor<tA16_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.I; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ar < 16u) {
                if (aok && (k0 + ac) < p.I) {
                    const device uint4* mp = (const device uint4*)(m_base + k0);
                    sa_dst[0] = mp[0]; sa_dst[1] = mp[1];
                } else {
                    sa_dst[0] = uint4(0u); sa_dst[1] = uint4(0u);
                }
            }
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.I, FC_M4_QS0, a16, gn_ok, align_ctrl);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn_out = n0 + uint(idx[0]);
                const uint lm = uint(idx[1]);
                if (lm < tb && gn_out < p.D) {
                    const uint sl = s_slots[lm];
                    slot_out[ulong(sl) * p.D + gn_out] = clamp_f16(cT[i] * s_tw[lm]);
                }
            }
        }
    } else {
        using tA32_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
        tA32_t tA(&sA[0][0], extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(
            32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.get_destination_cooperative_tensor<tA32_t, tB_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.I; k0 += 64u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (aok && (k0 + ac) < p.I) {
                const device uint4* mp = (const device uint4*)(m_base + k0);
                sa_dst[0] = mp[0]; sa_dst[1] = mp[1];
            } else {
                sa_dst[0] = uint4(0u); sa_dst[1] = uint4(0u);
            }
            m4_dequant_w32_scheme(row_w, row_s, row_b, sb_dst, k0 + bc, p.I, FC_M4_QS0, a16, gn_ok, align_ctrl);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn_out = n0 + uint(idx[0]);
                const uint lm = uint(idx[1]);
                if (lm < tb && gn_out < p.D) {
                    const uint sl = s_slots[lm];
                    slot_out[ulong(sl) * p.D + gn_out] = clamp_f16(cT[i] * s_tw[lm]);
                }
            }
        }
    }
}
