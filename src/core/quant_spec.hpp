#pragma once

#include "json.hpp"
#include "core/mometal_quant_scheme.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mi {

struct QuantSpec {
    uint8_t  bits         = 4u;  // 3, 4, 5, 6, 8 for affine quantized; 16 for unquantized BF16/F16
    uint16_t group_size   = 64u; // 32, 64, 128 for affine quantized; 0 for unquantized
    uint8_t  unquant_kind = 0u;  // 0 = affine quantized, 1 = BF16, 2 = F16

    static constexpr QuantSpec q4_g64() noexcept { return QuantSpec{4u, 64u, 0u}; }
    static constexpr QuantSpec bf16() noexcept   { return QuantSpec{16u, 0u, 1u}; }
    static constexpr QuantSpec f16() noexcept    { return QuantSpec{16u, 0u, 2u}; }

    constexpr bool is_unquantized() const noexcept { return unquant_kind != 0u; }
    constexpr bool is_bf16() const noexcept        { return unquant_kind == 1u; }
    constexpr bool is_f16() const noexcept         { return unquant_kind == 2u; }
    constexpr bool is_q4_g64() const noexcept {
        return unquant_kind == 0u && bits == 4u && group_size == 64u;
    }

    constexpr bool valid() const noexcept {
        if (unquant_kind == 1u || unquant_kind == 2u) return bits == 16u;
        if (unquant_kind != 0u) return false;
        const bool ok_b = (bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u);
        const bool ok_g = (group_size == 32u || group_size == 64u || group_size == 128u);
        return ok_b && ok_g;
    }

    constexpr uint32_t scheme_code() const noexcept {
        if (unquant_kind == 1u) return qscheme::QSCHEME_BF16;
        if (unquant_kind == 2u) return qscheme::QSCHEME_F16;
        const uint32_t bc = (bits == 4u) ? qscheme::QSCHEME_BITS_Q4 :
                            (bits == 8u) ? qscheme::QSCHEME_BITS_Q8 :
                            (bits == 6u) ? qscheme::QSCHEME_BITS_Q6 :
                            (bits == 5u) ? qscheme::QSCHEME_BITS_Q5 :
                            (bits == 3u) ? qscheme::QSCHEME_BITS_Q3 : qscheme::QSCHEME_BITS_Q4;
        const uint32_t gc = (group_size == 32u)  ? qscheme::QSCHEME_GS_32 :
                            (group_size == 128u) ? qscheme::QSCHEME_GS_128 : qscheme::QSCHEME_GS_64;
        return qscheme::qscheme_make(bc, gc);
    }

    static constexpr QuantSpec from_scheme_code(uint32_t code) noexcept {
        const uint32_t bc = qscheme::qscheme_bits_code(code & 0xFFu);
        if (bc == qscheme::QSCHEME_BITS_BF16) return bf16();
        if (bc == qscheme::QSCHEME_BITS_F16)  return f16();
        return QuantSpec{
            static_cast<uint8_t>(qscheme::qscheme_bits(code)),
            static_cast<uint16_t>(qscheme::qscheme_gs(code)),
            0u
        };
    }

    constexpr size_t row_bytes(uint64_t in_dim) const noexcept {
        return is_unquantized()
            ? static_cast<size_t>(in_dim * 2ull)
            : static_cast<size_t>((in_dim * static_cast<uint64_t>(bits)) >> 3u);
    }

    constexpr size_t groups(uint64_t in_dim) const noexcept {
        return (is_unquantized() || group_size == 0u)
            ? 0u
            : static_cast<size_t>(in_dim / static_cast<uint64_t>(group_size));
    }

    constexpr size_t scale_row_bytes(uint64_t in_dim) const noexcept {
        return groups(in_dim) * sizeof(uint16_t);
    }

    std::string describe() const;

    constexpr bool operator==(const QuantSpec& o) const noexcept {
        return bits == o.bits && group_size == o.group_size && unquant_kind == o.unquant_kind;
    }
    constexpr bool operator!=(const QuantSpec& o) const noexcept { return !(*this == o); }
};

// Parsed per-tensor quantization configuration from MLX config.json (`quantization` / `quantization_config`).
// Automatically normalizes `language_model.` prefixes when looking up tensor names.
class QuantConfigMap {
public:
    QuantConfigMap() = default;

    static QuantConfigMap from_json(const Json& root_cfg);
    static QuantConfigMap from_config_file(const std::string& config_json_path);

    bool loaded() const noexcept { return loaded_; }
    QuantSpec default_spec() const noexcept { return default_spec_; }
    const std::string& mode() const noexcept { return mode_; }
    size_t num_overrides() const noexcept { return overrides_.size(); }

    // Looks up a per-tensor override by prefix name (without `.weight`/`.scales`/`.biases`),
    // trying exact key, stripping `language_model.`, and adding `language_model.`.
    std::optional<QuantSpec> find_override(const std::string& prefix) const;

    // Returns true if config.json explicitly marked this tensor as unquantized (`false`).
    bool is_explicitly_unquantized(const std::string& prefix) const;

    // Returns true if config.json marked this tensor (or default mode) as MLX NVFP4 (4-bit, group_size=16).
    bool is_nvfp4(const std::string& prefix) const;
    size_t num_nvfp4_overrides() const noexcept { return nvfp4_keys_.size(); }

    // Resolves the exact QuantSpec for a quantized tensor given its prefix name, packed uint32
    // weight inner dimension (`w_words`), scales inner dimension (`scale_groups`), and optional
    // known logical `in_dim` (`expected_in_dim == 0` when unknown). Cross-checks config against
    // physical tensor shapes and throws on unsupported or inconsistent dimensions.
    QuantSpec resolve_quantized(const std::string& prefix,
                                int64_t w_words,
                                int64_t scale_groups,
                                int64_t expected_in_dim = 0) const;

    // Infers logical `in_dim` for a quantized tensor using resolved QuantSpec and `w_words`.
    uint32_t resolve_in_dim(const std::string& prefix,
                            int64_t w_words,
                            int64_t scale_groups,
                            int64_t expected_in_dim = 0,
                            QuantSpec* out_spec = nullptr) const;

private:
    bool loaded_ = false;
    QuantSpec default_spec_ = QuantSpec::q4_g64();
    std::string mode_ = "affine";
    std::unordered_map<std::string, QuantSpec> overrides_;
    std::unordered_set<std::string> unquantized_keys_;
    std::unordered_set<std::string> nvfp4_keys_;
};

// Human-readable summary of all quantization specs used in a loaded model
// (e.g. "4-bit affine g64 (mlx)" when uniform, or "dynamic affine (q4/q5/q8 g64)").
std::string summarize_quant_specs(const std::vector<QuantSpec>& specs);

// Pure-C++20 CPU MLX affine bit-packing primitives (bit-exact with mlx.core.quantize/dequantize).
// Supports bits in {3, 4, 5, 6, 8} and group_size in {32, 64, 128} (in_dim must be a multiple of 8
// for code pack/unpack and a multiple of group_size for dequantization).
void unpack_mlx_affine_codes_u8(const uint8_t* w_row, uint32_t in_dim, uint8_t bits, uint8_t* out_codes);
void pack_mlx_affine_codes_u8(const uint8_t* codes, uint32_t in_dim, uint8_t bits, uint8_t* out_w_row);

// Dequantizes one row of MLX affine weights (BF16 scales/biases) or unquantized BF16/F16 row into FP32.
void dequant_mlx_row_f32(const uint8_t* w_row,
                         const uint16_t* s_row_bf16,
                         const uint16_t* b_row_bf16,
                         uint32_t in_dim,
                         const QuantSpec& spec,
                         float* out_f32,
                         float weight_scale = 1.0f);

// Dequantizes one row of MLX affine weights with FP32 scales/biases into FP32 (for bit-exact testing).
void dequant_mlx_row_f32_fp32sb(const uint8_t* w_row,
                                const float* s_row_f32,
                                const float* b_row_f32,
                                uint32_t in_dim,
                                const QuantSpec& spec,
                                float* out_f32,
                                float weight_scale = 1.0f);

// Losslessly promotes `num_rows` quantized rows from `src_spec` to `dst_spec`.
// Requires !src_spec.is_unquantized(), !dst_spec.is_unquantized(),
// dst_spec.bits >= src_spec.bits, dst_spec.group_size <= src_spec.group_size,
// and (src_spec.group_size % dst_spec.group_size) == 0.
void promote_mlx_affine_rows(const uint8_t* src_w, const uint16_t* src_s, const uint16_t* src_b,
                             uint32_t num_rows, uint32_t in_dim, const QuantSpec& src_spec,
                             uint8_t* dst_w, uint16_t* dst_s, uint16_t* dst_b,
                             const QuantSpec& dst_spec);

} // namespace mi
