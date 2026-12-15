#include "quant_spec.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace mi {

namespace {

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    __fp16 fp;
    std::memcpy(&fp, &h, sizeof(fp));
    return static_cast<float>(fp);
}

inline uint16_t ld_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t ld_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

std::string strip_prefix(const std::string& s, const char* pfx) {
    const size_t n = std::strlen(pfx);
    if (s.size() > n && s.compare(0, n, pfx) == 0) return s.substr(n);
    return {};
}

bool parse_spec_obj(const Json& obj, const QuantSpec& fallback, QuantSpec& out,
                    std::string* mode_out = nullptr, bool* is_nvfp4_out = nullptr) {
    if (is_nvfp4_out) *is_nvfp4_out = false;
    if (!obj.is_object()) return false;
    QuantSpec sp = fallback;
    if (obj.contains("bits") && obj["bits"].is_int()) {
        const int64_t b = obj["bits"].as_int();
        if (b < 1 || b > 16) return false;
        sp.bits = static_cast<uint8_t>(b);
    }
    if (obj.contains("group_size") && obj["group_size"].is_int()) {
        const int64_t g = obj["group_size"].as_int();
        if (g < 1 || g > 1024) return false;
        sp.group_size = static_cast<uint16_t>(g);
    }
    if (obj.contains("mode") && obj["mode"].is_string()) {
        const std::string& m = obj["mode"].as_string();
        if (mode_out) *mode_out = m;
        if (m == "nvfp4") {
            if (sp.bits != 4u || sp.group_size != 16u) {
                throw std::runtime_error("Unsupported NVFP4 quantization spec (expected bits=4, group_size=16, got bits=" +
                                         std::to_string(sp.bits) + ", group_size=" + std::to_string(sp.group_size) + ")");
            }
            if (is_nvfp4_out) *is_nvfp4_out = true;
            sp.unquant_kind = 0u;
            out = sp;
            return true;
        }
        if (m == "omlx_oqh" || m.rfind("oqh", 0) == 0 || m == "trellis" || m == "flint") {
            throw std::runtime_error(
                "Unsupported oMLX Flint/trellis quantization mode '" + m +
                "'; use an affine/NVFP4 oQe checkpoint (e.g., Inkling-2-Mini-oQ3e-mtp, oQ4e-mtp, or oQ6e-mtp) instead");
        }
        if (m != "affine") {
            throw std::runtime_error("Unsupported MLX quantization mode '" + m + "' (only 'affine' and 'nvfp4' are supported)");
        }
    }
    sp.unquant_kind = 0u;
    out = sp;
    return true;
}

} // namespace

std::string QuantSpec::describe() const {
    if (is_bf16()) return "bf16";
    if (is_f16()) return "f16";
    return "q" + std::to_string(bits) + "_g" + std::to_string(group_size);
}

QuantConfigMap QuantConfigMap::from_json(const Json& root_cfg) {
    QuantConfigMap map;
    if (!root_cfg.is_object()) return map;

    const Json* qcfg = nullptr;
    if (root_cfg.contains("quantization") && root_cfg["quantization"].is_object()) {
        qcfg = &root_cfg["quantization"];
    } else if (root_cfg.contains("quantization_config") && root_cfg["quantization_config"].is_object()) {
        qcfg = &root_cfg["quantization_config"];
    } else if (root_cfg.contains("text_config") && root_cfg["text_config"].is_object()) {
        const Json& tc = root_cfg["text_config"];
        if (tc.contains("quantization") && tc["quantization"].is_object()) {
            qcfg = &tc["quantization"];
        } else if (tc.contains("quantization_config") && tc["quantization_config"].is_object()) {
            qcfg = &tc["quantization_config"];
        }
    }
    if (!qcfg) return map;

    map.loaded_ = true;
    QuantSpec def = QuantSpec::q4_g64();
    bool def_is_nvfp4 = false;
    parse_spec_obj(*qcfg, def, def, &map.mode_, &def_is_nvfp4);
    if (!def_is_nvfp4 && !def.valid()) {
        throw std::runtime_error("Unsupported default quantization spec: " + def.describe());
    }
    map.default_spec_ = def_is_nvfp4 ? QuantSpec::q4_g64() : def;

    for (const auto& [k, v] : qcfg->as_object()) {
        if (k == "bits" || k == "group_size" || k == "mode" || k == "quant_method") continue;
        if (v.is_bool() && !v.as_bool(true)) {
            map.unquantized_keys_.insert(k);
            continue;
        }
        if (v.is_object()) {
            QuantSpec sp = map.default_spec_;
            bool ov_is_nvfp4 = false;
            if (parse_spec_obj(v, map.default_spec_, sp, nullptr, &ov_is_nvfp4)) {
                if (ov_is_nvfp4) {
                    map.nvfp4_keys_.insert(k);
                } else {
                    map.overrides_.emplace(k, sp);
                }
            }
        }
    }
    return map;
}

QuantConfigMap QuantConfigMap::from_config_file(const std::string& config_json_path) {
    std::ifstream ifs(config_json_path);
    if (!ifs) return QuantConfigMap{};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const Json root = parse_json(oss.str());
    return from_json(root);
}

std::optional<QuantSpec> QuantConfigMap::find_override(const std::string& prefix) const {
    if (overrides_.empty()) return std::nullopt;
    auto check_key = [&](const std::string& k) -> std::optional<QuantSpec> {
        if (k.empty()) return std::nullopt;
        auto it = overrides_.find(k);
        if (it != overrides_.end()) return it->second;
        return std::nullopt;
    };
    if (auto r = check_key(prefix)) return r;
    if (auto s = strip_prefix(prefix, "language_model."); !s.empty()) {
        if (auto r = check_key(s)) return r;
    } else {
        if (auto r = check_key("language_model." + prefix)) return r;
    }
    if (auto s = strip_prefix(prefix, "model."); !s.empty()) {
        if (auto r = check_key(s)) return r;
        if (auto r = check_key("language_model.model." + s)) return r;
    }
    return std::nullopt;
}

bool QuantConfigMap::is_explicitly_unquantized(const std::string& prefix) const {
    if (unquantized_keys_.empty()) return false;
    if (unquantized_keys_.count(prefix) > 0) return true;
    if (auto s = strip_prefix(prefix, "language_model."); !s.empty()) {
        if (unquantized_keys_.count(s) > 0) return true;
    } else if (unquantized_keys_.count("language_model." + prefix) > 0) {
        return true;
    }
    return false;
}

bool QuantConfigMap::is_nvfp4(const std::string& prefix) const {
    if (nvfp4_keys_.count(prefix) > 0) return true;
    if (auto s = strip_prefix(prefix, "language_model."); !s.empty()) {
        if (nvfp4_keys_.count(s) > 0) return true;
    } else if (nvfp4_keys_.count("language_model." + prefix) > 0) {
        return true;
    }
    if (auto s = strip_prefix(prefix, "model."); !s.empty()) {
        if (nvfp4_keys_.count(s) > 0) return true;
        if (nvfp4_keys_.count("language_model.model." + s) > 0) return true;
    }
    if (mode_ == "nvfp4" && !find_override(prefix) && !is_explicitly_unquantized(prefix)) {
        return true;
    }
    return false;
}

QuantSpec QuantConfigMap::resolve_quantized(const std::string& prefix,
                                            int64_t w_words,
                                            int64_t scale_groups,
                                            int64_t expected_in_dim) const {
    if (w_words <= 0 || scale_groups <= 0) {
        throw std::runtime_error("Invalid quantized tensor dimensions for '" + prefix + "'");
    }

    auto matches_shapes = [&](const QuantSpec& sp, int64_t in_dim_hint) -> bool {
        if (!sp.valid() || sp.is_unquantized()) return false;
        const int64_t total_bits = w_words * 32LL;
        if ((total_bits % sp.bits) != 0) return false;
        const int64_t in_from_w = total_bits / sp.bits;
        const int64_t in_from_s = scale_groups * static_cast<int64_t>(sp.group_size);
        if (in_from_w != in_from_s) return false;
        if (in_dim_hint > 0 && in_from_w != in_dim_hint) return false;
        return true;
    };

    // 1. Try explicit override from config.json first.
    if (auto ov = find_override(prefix)) {
        if (matches_shapes(*ov, expected_in_dim)) return *ov;
        // If expected_in_dim is known, cross-check exact derivation below before failing.
    }

    // 2. Try default spec from config.json (or Q4_G64 when no config.json is loaded).
    if (matches_shapes(default_spec_, expected_in_dim)) {
        return default_spec_;
    }

    // 3. When expected_in_dim is known, derive exact (bits, group_size) directly from shapes.
    if (expected_in_dim > 0) {
        const int64_t total_bits = w_words * 32LL;
        if ((total_bits % expected_in_dim) == 0 && (expected_in_dim % scale_groups) == 0) {
            const int64_t b = total_bits / expected_in_dim;
            const int64_t g = expected_in_dim / scale_groups;
            const QuantSpec derived{static_cast<uint8_t>(b), static_cast<uint16_t>(g), 0u};
            if (derived.valid() && matches_shapes(derived, expected_in_dim)) {
                return derived;
            }
        }
    }

    // 4. Fallback: search supported (bits, group_size) pairs if exactly one matches (w_words, scale_groups).
    std::vector<QuantSpec> candidates;
    static constexpr uint8_t kBits[] = {4u, 8u, 6u, 5u, 3u};
    static constexpr uint16_t kGs[]  = {64u, 32u, 128u};
    for (uint8_t b : kBits) {
        for (uint16_t g : kGs) {
            const QuantSpec cand{b, g, 0u};
            if (matches_shapes(cand, expected_in_dim)) candidates.push_back(cand);
        }
    }
    if (candidates.size() == 1u) return candidates[0];

    std::ostringstream oss;
    oss << "Cannot resolve quantization spec for '" << prefix
        << "' (w_words=" << w_words << ", scale_groups=" << scale_groups;
    if (expected_in_dim > 0) oss << ", expected_in_dim=" << expected_in_dim;
    oss << ", default=" << default_spec_.describe() << ")";
    throw std::runtime_error(oss.str());
}

uint32_t QuantConfigMap::resolve_in_dim(const std::string& prefix,
                                        int64_t w_words,
                                        int64_t scale_groups,
                                        int64_t expected_in_dim,
                                        QuantSpec* out_spec) const {
    const QuantSpec sp = resolve_quantized(prefix, w_words, scale_groups, expected_in_dim);
    if (out_spec) *out_spec = sp;
    return static_cast<uint32_t>((w_words * 32LL) / sp.bits);
}

std::string summarize_quant_specs(const std::vector<QuantSpec>& specs) {
    if (specs.empty()) return "4-bit affine g64 (mlx)";
    bool all_q4_g64 = true;
    std::set<uint8_t> bit_set;
    std::set<uint16_t> gs_set;
    bool has_bf16 = false;
    bool has_f16 = false;
    for (const QuantSpec& sp : specs) {
        if (!sp.is_q4_g64()) all_q4_g64 = false;
        if (sp.is_bf16()) {
            has_bf16 = true;
        } else if (sp.is_f16()) {
            has_f16 = true;
        } else {
            bit_set.insert(sp.bits);
            gs_set.insert(sp.group_size);
        }
    }
    if (all_q4_g64) return "4-bit affine g64 (mlx)";

    std::ostringstream oss;
    oss << "dynamic affine (";
    bool first = true;
    for (uint8_t b : bit_set) {
        if (!first) oss << "/";
        oss << "q" << static_cast<int>(b);
        first = false;
    }
    if (has_bf16) {
        if (!first) oss << "/";
        oss << "bf16";
        first = false;
    }
    if (has_f16) {
        if (!first) oss << "/";
        oss << "f16";
    }
    if (!gs_set.empty()) {
        oss << " ";
        bool gfirst = true;
        for (uint16_t g : gs_set) {
            if (!gfirst) oss << "/";
            oss << "g" << g;
            gfirst = false;
        }
    }
    oss << ")";
    return oss.str();
}

void unpack_mlx_affine_codes_u8(const uint8_t* w_row, uint32_t in_dim, uint8_t bits, uint8_t* out_codes) {
    if ((in_dim & 7u) != 0u) {
        throw std::invalid_argument("unpack_mlx_affine_codes_u8: in_dim must be a multiple of 8");
    }
    const uint32_t n_chunks = in_dim >> 3u;
    switch (bits) {
        case 4u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t w = ld_u32_le(w_row + size_t(c) * 4u);
                uint8_t* d = out_codes + size_t(c) * 8u;
                for (uint32_t i = 0u; i < 8u; ++i) d[i] = static_cast<uint8_t>((w >> (4u * i)) & 15u);
            }
            return;
        }
        case 8u: {
            std::memcpy(out_codes, w_row, in_dim);
            return;
        }
        case 3u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* p = w_row + size_t(c) * 3u;
                const uint32_t v = static_cast<uint32_t>(p[0])
                                 | (static_cast<uint32_t>(p[1]) << 8u)
                                 | (static_cast<uint32_t>(p[2]) << 16u);
                uint8_t* d = out_codes + size_t(c) * 8u;
                for (uint32_t i = 0u; i < 8u; ++i) d[i] = static_cast<uint8_t>((v >> (3u * i)) & 7u);
            }
            return;
        }
        case 5u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* p = w_row + size_t(c) * 5u;
                const uint32_t lo = ld_u32_le(p);
                const uint32_t hi = static_cast<uint32_t>(p[4]);
                uint8_t* d = out_codes + size_t(c) * 8u;
                d[0] = static_cast<uint8_t>(lo & 31u);
                d[1] = static_cast<uint8_t>((lo >> 5u) & 31u);
                d[2] = static_cast<uint8_t>((lo >> 10u) & 31u);
                d[3] = static_cast<uint8_t>((lo >> 15u) & 31u);
                d[4] = static_cast<uint8_t>((lo >> 20u) & 31u);
                d[5] = static_cast<uint8_t>((lo >> 25u) & 31u);
                d[6] = static_cast<uint8_t>(((lo >> 30u) | (hi << 2u)) & 31u);
                d[7] = static_cast<uint8_t>((hi >> 3u) & 31u);
            }
            return;
        }
        case 6u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* p = w_row + size_t(c) * 6u;
                const uint32_t lo = ld_u32_le(p);
                const uint32_t hi = static_cast<uint32_t>(ld_u16_le(p + 4u));
                uint8_t* d = out_codes + size_t(c) * 8u;
                d[0] = static_cast<uint8_t>(lo & 63u);
                d[1] = static_cast<uint8_t>((lo >> 6u) & 63u);
                d[2] = static_cast<uint8_t>((lo >> 12u) & 63u);
                d[3] = static_cast<uint8_t>((lo >> 18u) & 63u);
                d[4] = static_cast<uint8_t>((lo >> 24u) & 63u);
                d[5] = static_cast<uint8_t>(((lo >> 30u) | (hi << 2u)) & 63u);
                d[6] = static_cast<uint8_t>((hi >> 4u) & 63u);
                d[7] = static_cast<uint8_t>((hi >> 10u) & 63u);
            }
            return;
        }
        default:
            throw std::invalid_argument("unpack_mlx_affine_codes_u8: unsupported bits=" + std::to_string(bits));
    }
}

void pack_mlx_affine_codes_u8(const uint8_t* codes, uint32_t in_dim, uint8_t bits, uint8_t* out_w_row) {
    if ((in_dim & 7u) != 0u) {
        throw std::invalid_argument("pack_mlx_affine_codes_u8: in_dim must be a multiple of 8");
    }
    const uint32_t n_chunks = in_dim >> 3u;
    switch (bits) {
        case 4u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* s = codes + size_t(c) * 8u;
                uint32_t w = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) w |= (static_cast<uint32_t>(s[i] & 15u) << (4u * i));
                std::memcpy(out_w_row + size_t(c) * 4u, &w, 4u);
            }
            return;
        }
        case 8u: {
            std::memcpy(out_w_row, codes, in_dim);
            return;
        }
        case 3u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* s = codes + size_t(c) * 8u;
                uint32_t v = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) v |= (static_cast<uint32_t>(s[i] & 7u) << (3u * i));
                uint8_t* p = out_w_row + size_t(c) * 3u;
                p[0] = static_cast<uint8_t>(v & 0xFFu);
                p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            }
            return;
        }
        case 5u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* s = codes + size_t(c) * 8u;
                uint64_t v = 0ull;
                for (uint32_t i = 0u; i < 8u; ++i) v |= (static_cast<uint64_t>(s[i] & 31u) << (5u * i));
                uint8_t* p = out_w_row + size_t(c) * 5u;
                for (uint32_t b = 0u; b < 5u; ++b) p[b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFull);
            }
            return;
        }
        case 6u: {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint8_t* s = codes + size_t(c) * 8u;
                uint64_t v = 0ull;
                for (uint32_t i = 0u; i < 8u; ++i) v |= (static_cast<uint64_t>(s[i] & 63u) << (6u * i));
                uint8_t* p = out_w_row + size_t(c) * 6u;
                for (uint32_t b = 0u; b < 6u; ++b) p[b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFull);
            }
            return;
        }
        default:
            throw std::invalid_argument("pack_mlx_affine_codes_u8: unsupported bits=" + std::to_string(bits));
    }
}

void dequant_mlx_row_f32(const uint8_t* w_row,
                         const uint16_t* s_row_bf16,
                         const uint16_t* b_row_bf16,
                         uint32_t in_dim,
                         const QuantSpec& spec,
                         float* out_f32,
                         float weight_scale) {
    if (spec.is_bf16()) {
        for (uint32_t i = 0u; i < in_dim; ++i) {
            out_f32[i] = bf16_bits_to_f32(ld_u16_le(w_row + size_t(i) * 2u)) * weight_scale;
        }
        return;
    }
    if (spec.is_f16()) {
        for (uint32_t i = 0u; i < in_dim; ++i) {
            out_f32[i] = f16_bits_to_f32(ld_u16_le(w_row + size_t(i) * 2u)) * weight_scale;
        }
        return;
    }
    if (!spec.valid() || (in_dim % spec.group_size) != 0u) {
        throw std::invalid_argument("dequant_mlx_row_f32: invalid QuantSpec or in_dim");
    }
    const uint32_t gs = spec.group_size;
    const uint32_t n_groups = in_dim / gs;
    uint8_t codes_buf[128];
    const size_t group_w_bytes = (size_t(gs) * spec.bits) >> 3u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = bf16_bits_to_f32(s_row_bf16[g]) * weight_scale;
        const float bi = bf16_bits_to_f32(b_row_bf16[g]) * weight_scale;
        unpack_mlx_affine_codes_u8(w_row + size_t(g) * group_w_bytes, gs, spec.bits, codes_buf);
        float* dst = out_f32 + size_t(g) * gs;
        for (uint32_t i = 0u; i < gs; ++i) {
            dst[i] = static_cast<float>(codes_buf[i]) * sc + bi;
        }
    }
}

void dequant_mlx_row_f32_fp32sb(const uint8_t* w_row,
                                const float* s_row_f32,
                                const float* b_row_f32,
                                uint32_t in_dim,
                                const QuantSpec& spec,
                                float* out_f32,
                                float weight_scale) {
    if (!spec.valid() || spec.is_unquantized() || (in_dim % spec.group_size) != 0u) {
        throw std::invalid_argument("dequant_mlx_row_f32_fp32sb: invalid QuantSpec or in_dim");
    }
    const uint32_t gs = spec.group_size;
    const uint32_t n_groups = in_dim / gs;
    uint8_t codes_buf[128];
    const size_t group_w_bytes = (size_t(gs) * spec.bits) >> 3u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = s_row_f32[g] * weight_scale;
        const float bi = b_row_f32[g] * weight_scale;
        unpack_mlx_affine_codes_u8(w_row + size_t(g) * group_w_bytes, gs, spec.bits, codes_buf);
        float* dst = out_f32 + size_t(g) * gs;
        for (uint32_t i = 0u; i < gs; ++i) {
            dst[i] = static_cast<float>(codes_buf[i]) * sc + bi;
        }
    }
}

void promote_mlx_affine_rows(const uint8_t* src_w, const uint16_t* src_s, const uint16_t* src_b,
                             uint32_t num_rows, uint32_t in_dim, const QuantSpec& src_spec,
                             uint8_t* dst_w, uint16_t* dst_s, uint16_t* dst_b,
                             const QuantSpec& dst_spec) {
    if (!src_spec.valid() || !dst_spec.valid() || src_spec.is_unquantized() || dst_spec.is_unquantized() ||
        dst_spec.bits < src_spec.bits || dst_spec.group_size > src_spec.group_size ||
        (src_spec.group_size % dst_spec.group_size) != 0u || (in_dim % src_spec.group_size) != 0u) {
        throw std::invalid_argument("promote_mlx_affine_rows: incompatible source/target QuantSpec");
    }
    const size_t src_w_rb = src_spec.row_bytes(in_dim);
    const size_t dst_w_rb = dst_spec.row_bytes(in_dim);
    const size_t src_g    = src_spec.groups(in_dim);
    const size_t dst_g    = dst_spec.groups(in_dim);
    const uint32_t g_rep  = src_spec.group_size / dst_spec.group_size;

    std::vector<uint8_t> codes(in_dim);
    for (uint32_t r = 0u; r < num_rows; ++r) {
        if (src_spec.bits == dst_spec.bits) {
            std::memcpy(dst_w + size_t(r) * dst_w_rb, src_w + size_t(r) * src_w_rb, dst_w_rb);
        } else {
            unpack_mlx_affine_codes_u8(src_w + size_t(r) * src_w_rb, in_dim, src_spec.bits, codes.data());
            pack_mlx_affine_codes_u8(codes.data(), in_dim, dst_spec.bits, dst_w + size_t(r) * dst_w_rb);
        }
        const uint16_t* sr = src_s + size_t(r) * src_g;
        const uint16_t* br = src_b + size_t(r) * src_g;
        uint16_t* ds = dst_s + size_t(r) * dst_g;
        uint16_t* db = dst_b + size_t(r) * dst_g;
        if (g_rep == 1u) {
            std::memcpy(ds, sr, dst_g * sizeof(uint16_t));
            std::memcpy(db, br, dst_g * sizeof(uint16_t));
        } else {
            for (size_t g = 0u; g < src_g; ++g) {
                for (uint32_t k = 0u; k < g_rep; ++k) {
                    ds[g * g_rep + k] = sr[g];
                    db[g * g_rep + k] = br[g];
                }
            }
        }
    }
}

} // namespace mi
