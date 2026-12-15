#pragma once

#include "memory_governor.hpp"
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

struct PrefixCacheHeader {
    char magic[8];        // "MICACHE1" (text only), "MICACHE2" (multimodal), "MICACHE3" (multimodal, V3 ext, checksum)
    uint64_t model_hash;  // compute_model_hash()
    uint32_t pos;         // number of cached tokens
    uint32_t reserved;    // bit 31: MTP state present. bit 30: MTP KV quantized, or DFlash state when bit 31 is clear.
                          // bit 29: MTP KV is 4-bit. bit 28: MICACHE_FLAG_ALIGNED16. bits 0..27: mtp_pos or df_kv_len.
    uint64_t state_bytes; // model state bytes, after token ids, MultimodalCacheMeta, image hashes, V3 ext and padding
};

inline constexpr uint32_t MICACHE_FLAG_ALIGNED16 = 0x10000000u;
inline constexpr uint32_t MICACHE_V3_FLAG_HAS_CHECKSUM = 0x00000001u;

struct MicacheV3Ext {
    uint32_t df_ring_valid_from = 0u;
    uint32_t flags = 0u;
    uint64_t payload_hash = 0ull; // compute_micache_v3_hash() of header, this struct, tokens, meta, image hashes, state
};

inline bool is_micache_v3(const PrefixCacheHeader& hdr) {
    return std::memcmp(hdr.magic, "MICACHE3", 8) == 0;
}

inline uint64_t micache_fast_hash64(const void* data, size_t len, uint64_t seed = 0x243F6A8885A308D3ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h0 = seed ^ 0x9E3779B97F4A7C15ull;
    uint64_t h1 = seed ^ 0xBF58476D1CE4E5B9ull;
    uint64_t h2 = seed ^ 0x94D049BB133111EBull;
    uint64_t h3 = seed ^ 0xD1B54A32D192ED03ull;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * 0x9E3779B185EBCA87ull;
        h1 = (h1 ^ w1) * 0xC2B2AE3D27D4EB4Full;
        h2 = (h2 ^ w2) * 0x165667B19E3779F9ull;
        h3 = (h3 ^ w3) * 0x85EBCA77C2B2AE63ull;
    }
    uint64_t h = (h0 ^ (h0 >> 33)) ^ ((h1 ^ (h1 >> 31)) * 0x9E3779B97F4A7C15ull) ^
                 ((h2 ^ (h2 >> 29)) * 0xBF58476D1CE4E5B9ull) ^ ((h3 ^ (h3 >> 27)) * 0x94D049BB133111EBull);
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x9E3779B185EBCA87ull;
    }
    for (; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    h ^= static_cast<uint64_t>(len);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

// Streaming equivalent of micache_fast_hash64(data, len, seed) producing the exact bit-identical 64-bit hash
// across arbitrary chunk sizes, enabling <=64 MiB F_NOCACHE streaming MICACHE3 saves with zero format change.
class MicacheFastHasher {
public:
    explicit MicacheFastHasher(uint64_t seed = 0x243F6A8885A308D3ull) noexcept
        : h0_(seed ^ 0x9E3779B97F4A7C15ull),
          h1_(seed ^ 0xBF58476D1CE4E5B9ull),
          h2_(seed ^ 0x94D049BB133111EBull),
          h3_(seed ^ 0xD1B54A32D192ED03ull) {}

    void update(const void* data, size_t len) noexcept {
        if (len == 0 || data == nullptr) return;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_len_ += len;

        if (tail_len_ > 0) {
            const size_t need = 32u - tail_len_;
            const size_t take = (len < need) ? len : need;
            std::memcpy(tail_ + tail_len_, p, take);
            tail_len_ += take;
            p += take;
            len -= take;
            if (tail_len_ == 32u) {
                fold32(tail_);
                tail_len_ = 0;
            }
        }
        while (len >= 32u) {
            fold32(p);
            p += 32u;
            len -= 32u;
        }
        if (len > 0) {
            std::memcpy(tail_, p, len);
            tail_len_ = len;
        }
    }

    uint64_t finalize() const noexcept {
        uint64_t h = (h0_ ^ (h0_ >> 33)) ^ ((h1_ ^ (h1_ >> 31)) * 0x9E3779B97F4A7C15ull) ^
                     ((h2_ ^ (h2_ >> 29)) * 0xBF58476D1CE4E5B9ull) ^ ((h3_ ^ (h3_ >> 27)) * 0x94D049BB133111EBull);
        size_t i = 0;
        for (; i + 8u <= tail_len_; i += 8u) {
            uint64_t w;
            std::memcpy(&w, tail_ + i, 8);
            h = (h ^ w) * 0x9E3779B185EBCA87ull;
        }
        for (; i < tail_len_; ++i) {
            h ^= tail_[i];
            h *= 1099511628211ull;
        }
        h ^= static_cast<uint64_t>(total_len_);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        return h ^ (h >> 31);
    }

private:
    inline void fold32(const uint8_t* p) noexcept {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p, 8);
        std::memcpy(&w1, p + 8, 8);
        std::memcpy(&w2, p + 16, 8);
        std::memcpy(&w3, p + 24, 8);
        h0_ = (h0_ ^ w0) * 0x9E3779B185EBCA87ull;
        h1_ = (h1_ ^ w1) * 0xC2B2AE3D27D4EB4Full;
        h2_ = (h2_ ^ w2) * 0x165667B19E3779F9ull;
        h3_ = (h3_ ^ w3) * 0x85EBCA77C2B2AE63ull;
    }

    uint64_t h0_, h1_, h2_, h3_;
    uint8_t tail_[32] = {};
    size_t tail_len_ = 0;
    size_t total_len_ = 0;
};

inline bool parse_micache_header(const PrefixCacheHeader& hdr, bool& is_v2_meta, bool& is_aligned16) {
    if (std::memcmp(hdr.magic, "MICACHE1", 8) == 0) {
        is_v2_meta = false;
        is_aligned16 = (hdr.reserved & MICACHE_FLAG_ALIGNED16) != 0u;
        return true;
    }
    if (std::memcmp(hdr.magic, "MICACHE2", 8) == 0) {
        is_v2_meta = true;
        is_aligned16 = (hdr.reserved & MICACHE_FLAG_ALIGNED16) != 0u;
        return true;
    }
    if (std::memcmp(hdr.magic, "MICACHE3", 8) == 0) {
        is_v2_meta = true;
        is_aligned16 = true;
        return true;
    }
    return false;
}

inline uint64_t micache_align16(uint64_t off) {
    return (off + 15ull) & ~15ull;
}

struct MultimodalCacheMeta {
    int32_t  rope_delta;
    uint32_t num_images;
};

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Prefix seed of compute_micache_v3_hash() covering everything before the state payload.
inline uint64_t compute_micache_v3_header_seed(
    const PrefixCacheHeader& hdr,
    const MicacheV3Ext& v3_ext,
    const void* tokens_ptr, size_t tok_bytes,
    const MultimodalCacheMeta& meta,
    const void* imgs_ptr, size_t img_bytes) noexcept {
    MicacheV3Ext ext_zero = v3_ext;
    ext_zero.payload_hash = 0ull;
    uint64_t ph = micache_fast_hash64(&hdr, sizeof(hdr), 0x243F6A8885A308D3ull);
    ph = micache_fast_hash64(&ext_zero, sizeof(ext_zero), ph);
    ph = micache_fast_hash64(tokens_ptr, tok_bytes, ph);
    ph = micache_fast_hash64(&meta, sizeof(meta), ph);
    if (img_bytes > 0 && imgs_ptr != nullptr) {
        ph = micache_fast_hash64(imgs_ptr, img_bytes, ph);
    }
    return ph;
}

inline uint64_t compute_micache_v3_hash(
    const PrefixCacheHeader& hdr,
    const MicacheV3Ext& v3_ext,
    const void* tokens_ptr, size_t tok_bytes,
    const MultimodalCacheMeta& meta,
    const void* imgs_ptr, size_t img_bytes,
    const void* state_ptr, size_t state_bytes) {
    uint64_t ph = compute_micache_v3_header_seed(hdr, v3_ext, tokens_ptr, tok_bytes, meta, imgs_ptr, img_bytes);
    ph = micache_fast_hash64(state_ptr, state_bytes, ph);
    return ph;
}

inline uint64_t compute_safetensors_dir_fingerprint(const std::string& model_dir, uint64_t* out_total_bytes = nullptr) {
    if (model_dir.empty()) {
        if (out_total_bytes) *out_total_bytes = 0ull;
        return 0ull;
    }
    // Cache per (model_dir, dir_mtime, per-shard stat signature) so repeated try_restore calls
    // avoid reopening shards while still invalidating immediately on any in-place byte edit.
    struct ShardStat {
        std::string name;
        ino_t ino = 0;
        off_t size = 0;
        time_t mtime_sec = 0;
        long   mtime_nsec = 0;
        time_t ctime_sec = 0;
        long   ctime_nsec = 0;
    };
    struct FpCacheEntry {
        std::filesystem::file_time_type dir_mtime{};
        std::vector<ShardStat> shards;
        uint64_t fp = 0;
        uint64_t total_bytes = 0;
        bool valid = false;
    };
    static std::mutex s_fp_mtx;
    static std::unordered_map<std::string, FpCacheEntry> s_fp_cache;
    std::error_code ec_mt;
    const auto cur_mtime = std::filesystem::last_write_time(model_dir, ec_mt);
    if (!ec_mt) {
        std::lock_guard<std::mutex> lk(s_fp_mtx);
        auto it = s_fp_cache.find(model_dir);
        if (it != s_fp_cache.end() && it->second.valid && it->second.dir_mtime == cur_mtime) {
            bool all_match = true;
            for (const auto& s : it->second.shards) {
                const std::filesystem::path full_p = std::filesystem::path(model_dir) / s.name;
                struct stat st{};
                if (::stat(full_p.c_str(), &st) != 0 ||
                    st.st_ino != s.ino ||
                    st.st_size != s.size ||
                    st.st_mtimespec.tv_sec != s.mtime_sec ||
                    st.st_mtimespec.tv_nsec != s.mtime_nsec ||
                    st.st_ctimespec.tv_sec != s.ctime_sec ||
                    st.st_ctimespec.tv_nsec != s.ctime_nsec) {
                    all_match = false;
                    break;
                }
            }
            if (all_match) {
                if (out_total_bytes) *out_total_bytes = it->second.total_bytes;
                return it->second.fp;
            }
        }
    }

    uint64_t total_bytes = 0ull;
    uint64_t fp = 14695981039346656037ull;
    std::error_code ec;
    std::vector<std::string> st_names;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ".safetensors") {
            st_names.push_back(entry.path().filename().string());
        }
    }
    std::sort(st_names.begin(), st_names.end());
    std::vector<ShardStat> shard_stats;
    shard_stats.reserve(st_names.size());
    uint8_t sample_buf[4096];
    for (const auto& fn : st_names) {
        const std::filesystem::path full_p = std::filesystem::path(model_dir) / fn;
        int fd = ::open(full_p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
            shard_stats.push_back(ShardStat{
                fn, st.st_ino, st.st_size,
                st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec,
                st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec
            });
            const uint64_t sz = static_cast<uint64_t>(st.st_size);
            total_bytes += sz;
            fp = fnv1a_64(fn.data(), fn.size(), fp);
            fp = fnv1a_64(&sz, sizeof(sz), fp);
            auto fold_slice = [&](uint64_t off) {
                if (off >= sz) return;
                const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(sample_buf), sz - off));
                ssize_t nr = ::pread(fd, sample_buf, want, static_cast<off_t>(off));
                if (nr > 0) {
                    fp = micache_fast_hash64(sample_buf, static_cast<size_t>(nr), fp);
                }
            };
            // Hash 4 KiB from the start, middle and end of each shard, so that replacing weights with
            // files of the same size still changes the fingerprint.
            fold_slice(0ull);
            if (sz > 2ull * sizeof(sample_buf)) {
                fold_slice((sz / 2ull) & ~7ull);
            }
            if (sz > sizeof(sample_buf)) {
                fold_slice(sz - sizeof(sample_buf));
            }
        }
        ::close(fd);
    }
    if (out_total_bytes) *out_total_bytes = total_bytes;
    const uint64_t res = st_names.empty() ? 0ull : fp;
    if (!ec_mt) {
        std::lock_guard<std::mutex> lk(s_fp_mtx);
        s_fp_cache[model_dir] = FpCacheEntry{cur_mtime, std::move(shard_stats), res, total_bytes, true};
    }
    return res;
}

inline uint64_t compute_model_hash(const ModelInfo& info) {
    // Drop the " + Quest(<budget>)" suffix, so runs with and without the sparse KV budget share checkpoints.
    std::string qd = info.quant_desc;
    size_t qp = qd.find(" + Quest(");
    if (qp != std::string::npos) {
        size_t qe = qd.find(')', qp);
        if (qe != std::string::npos) qd.erase(qp, qe - qp + 1);
    }
    // The ANE pack format is part of quant_desc as " + ANE(<tag>)".
    std::string ane_tag;
    const size_t ap = qd.find(" + ANE(");
    if (ap != std::string::npos) {
        const size_t ts = ap + 7;
        const size_t te = qd.find(')', ts);
        if (te != std::string::npos) ane_tag = qd.substr(ts, te - ts);
    }
    uint64_t scanned_bytes = 0ull;
    std::error_code ec_canon;
    const std::filesystem::path canon_p = info.model_dir.empty()
        ? std::filesystem::path{}
        : std::filesystem::weakly_canonical(std::filesystem::path(info.model_dir), ec_canon);
    const std::string model_dir_key = (!ec_canon && !canon_p.empty()) ? canon_p.string() : info.model_dir;
    const uint64_t weight_fp = compute_safetensors_dir_fingerprint(model_dir_key, &scanned_bytes);
    uint64_t weight_bytes = static_cast<uint64_t>(info.mapped_weight_bytes);
    if (weight_bytes == 0) weight_bytes = scanned_bytes;
    uint64_t h = fnv1a_64(info.arch.data(), info.arch.size());
    h = fnv1a_64(model_dir_key.data(), model_dir_key.size(), h);
    h = fnv1a_64(qd.data(), qd.size(), h);
    h = fnv1a_64(&info.num_layers, sizeof(info.num_layers), h);
    h = fnv1a_64(&info.num_visits, sizeof(info.num_visits), h);
    h = fnv1a_64(&info.vocab_size, sizeof(info.vocab_size), h);
    h = fnv1a_64(&info.hidden_size, sizeof(info.hidden_size), h);
    h = fnv1a_64(&weight_bytes, sizeof(weight_bytes), h);
    h = fnv1a_64(&weight_fp, sizeof(weight_fp), h);
    if (!ane_tag.empty()) {
        h = fnv1a_64(ane_tag.data(), ane_tag.size(), h);
    }
    return h;
}

inline std::string token_prefix_filename(uint64_t model_hash, const std::vector<int>& tokens,
                                         const std::vector<uint64_t>& image_hashes = {}) {
    uint64_t h = fnv1a_64(&model_hash, sizeof(model_hash));
    h = fnv1a_64(tokens.data(), tokens.size() * sizeof(int), h);
    if (!image_hashes.empty()) {
        h = fnv1a_64(image_hashes.data(), image_hashes.size() * sizeof(uint64_t), h);
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%016llx_%zu.micache",
                  static_cast<unsigned long long>(h), tokens.size());
    return std::string(buf);
}

class PrefixCacheManager {
public:
    static constexpr uint64_t kDefaultMaxBytes = 6ull * 1024 * 1024 * 1024;

    explicit PrefixCacheManager(std::string dir, uint64_t max_bytes = kDefaultMaxBytes)
        : dir_(std::move(dir)), max_bytes_(max_bytes) {
        if (!dir_.empty()) {
            std::filesystem::create_directories(dir_);
            reap_stale_tmp(std::chrono::seconds(60));
        }
    }

    bool enabled() const { return !dir_.empty(); }
    uint64_t max_bytes() const { return max_bytes_; }

    // Restores the longest cached prefix, text or multimodal, that is shorter than prompt_ids. Returns its length or 0.
    int try_restore(Model& model, const std::vector<int>& prompt_ids, std::vector<int>& restored_tokens,
                    const std::vector<uint64_t>& req_image_hashes = {},
                    std::vector<uint64_t>* restored_image_hashes = nullptr) const {
        if (restored_image_hashes) restored_image_hashes->clear();
        if (dir_.empty() || prompt_ids.size() < 2) return 0;

        // Wait for a save in flight to rename its .tmp to .micache before scanning dir_.
        model.wait_pending_save();

        uint64_t want_hash = compute_model_hash(model.info());
        const uint32_t max_seq = (model.info().max_seq_len > 0)
            ? static_cast<uint32_t>(model.info().max_seq_len) : UINT32_MAX;

        struct FileEntry {
            size_t hint_len; // from the "_<len>.micache" file name; 0 if has_hint is false (the file is still checked)
            bool has_hint;
            std::filesystem::path path;
        };
        std::vector<FileEntry> files;

        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code fec;
            if (entry.is_symlink(fec) || fec) continue;
            if (!entry.is_regular_file(fec) || fec || entry.path().extension() != ".micache") continue;
            uint64_t fsz = entry.file_size(fec);
            if (fec || fsz < sizeof(PrefixCacheHeader)) continue;

            // The token count in "<hash>_<len>.micache" rules out a checkpoint that is not shorter than
            // the prompt without opening it, and later orders the rest longest first.
            size_t hint_len = 0;
            bool has_hint = parse_filename_len_hint(entry.path().filename().string(), hint_len);
            if (has_hint && (hint_len == 0 || hint_len >= prompt_ids.size() || hint_len > max_seq)) {
                continue;
            }
            files.push_back(FileEntry{hint_len, has_hint, entry.path()});
        }
        if (files.empty()) return 0;

        // Files without a length hint come first, so their `hdr.pos` is known. Hinted files follow in
        // descending `hint_len` order, which lets the loop return as soon as the longest match loads.
        std::sort(files.begin(), files.end(), [](const FileEntry& a, const FileEntry& b) {
            if (a.has_hint != b.has_hint) return !a.has_hint;
            return a.hint_len > b.hint_len;
        });

        struct Candidate {
            size_t len;
            std::string path;
        };
        std::vector<Candidate> candidates;
        std::vector<int> cached_ids;
        std::vector<uint64_t> cached_imgs;

        auto max_candidate_len = [&]() -> size_t {
            size_t best = 0;
            for (const auto& c : candidates) {
                if (c.len > best) best = c.len;
            }
            return best;
        };

        auto try_load_candidate = [&](const std::string& cand_path) -> int {
            std::vector<uint64_t> loaded_imgs;
            if (model.load_state_from_file(cand_path, restored_tokens, loaded_imgs)) {
                std::error_code tec;
                std::filesystem::last_write_time(cand_path, std::filesystem::file_time_type::clock::now(), tec);
                record_saved_ckpt(want_hash, restored_tokens, loaded_imgs, cand_path);
                if (restored_image_hashes) *restored_image_hashes = std::move(loaded_imgs);
                return static_cast<int>(restored_tokens.size());
            }
            return 0;
        };

        for (const auto& fe : files) {
            // Every hinted file longer than `fe.hint_len` has been checked. Load a candidate that is at
            // least that long now, without opening the shorter files.
            if (fe.has_hint && !candidates.empty()) {
                std::sort(candidates.begin(), candidates.end(),
                          [](const Candidate& a, const Candidate& b) { return a.len > b.len; });
                if (candidates.front().len >= fe.hint_len) {
                    for (const auto& cand : candidates) {
                        if (cand.len < fe.hint_len) break;
                        int n_loaded = try_load_candidate(cand.path);
                        if (n_loaded > 0) return n_loaded;
                    }
                    candidates.erase(
                        std::remove_if(candidates.begin(), candidates.end(),
                                       [&](const Candidate& c) { return c.len >= fe.hint_len; }),
                        candidates.end());
                }
            }

            std::ifstream ifs(fe.path, std::ios::binary);
            if (!ifs) continue;
            ifs.seekg(0, std::ios::end);
            const std::streamoff end_off = ifs.tellg();
            if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) continue;
            const uint64_t fsz = static_cast<uint64_t>(end_off);
            ifs.seekg(0, std::ios::beg);
            PrefixCacheHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs) continue;
            bool is_v2_meta = false, is_aligned16 = false;
            if (!parse_micache_header(hdr, is_v2_meta, is_aligned16)) continue;
            const bool is_v3 = is_micache_v3(hdr);
            if (hdr.model_hash != want_hash) continue;
            if (hdr.pos == 0 || hdr.pos >= prompt_ids.size() || hdr.pos > max_seq) continue;

            uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
            uint64_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;
            if (cursor > fsz) continue;

            cached_ids.resize(hdr.pos);
            ifs.read(reinterpret_cast<char*>(cached_ids.data()), static_cast<std::streamsize>(tok_bytes));
            if (!ifs) continue;
            if (std::memcmp(cached_ids.data(), prompt_ids.data(), static_cast<size_t>(tok_bytes)) != 0) continue;

            uint32_t cached_num_imgs = 0u;
            if (is_v2_meta) {
                if (fsz - cursor < sizeof(MultimodalCacheMeta)) continue;
                MultimodalCacheMeta meta{};
                ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
                cursor += sizeof(meta);
                if (!ifs || meta.num_images > req_image_hashes.size()) continue;
                cached_num_imgs = meta.num_images;
                uint64_t img_bytes = static_cast<uint64_t>(meta.num_images) * sizeof(uint64_t);
                if (fsz - cursor < img_bytes) continue;
                if (meta.num_images > 0) {
                    cached_imgs.resize(meta.num_images);
                    ifs.read(reinterpret_cast<char*>(cached_imgs.data()), static_cast<std::streamsize>(img_bytes));
                    if (!ifs) continue;
                    if (!std::equal(cached_imgs.begin(), cached_imgs.end(), req_image_hashes.begin())) continue;
                }
                cursor += img_bytes;
            }
            if (is_v3) {
                if (fsz - cursor < sizeof(MicacheV3Ext)) continue;
                MicacheV3Ext ext{};
                ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
                cursor += sizeof(ext);
                if (!ifs || (ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) continue;
            }
            // A multimodal prefix must not end inside an image span, and must hold as many spans as cached images.
            const int img_tok = model.image_token_id();
            if (img_tok >= 0 && (!req_image_hashes.empty() || cached_num_imgs > 0u)) {
                if (prompt_ids[hdr.pos - 1] == img_tok && prompt_ids[hdr.pos] == img_tok) continue;
                size_t spans_in_prefix = 0;
                for (size_t k = 0; k < hdr.pos; ++k) {
                    if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) {
                        ++spans_in_prefix;
                    }
                }
                if (spans_in_prefix != cached_num_imgs) continue;
            }
            if (is_aligned16) {
                cursor = micache_align16(cursor);
                if (cursor > fsz) continue;
            }

            // Skip a truncated or over-long file here, so a damaged file does not hide a shorter valid checkpoint.
            if (hdr.state_bytes != fsz - cursor) continue;

            // All unhinted files have been inspected and the remaining hinted files have `hint_len <= fe.hint_len`,
            // so a file whose hint is exact and at least as long as every pending candidate is the longest match.
            if (fe.has_hint && hdr.pos == fe.hint_len && hdr.pos >= max_candidate_len()) {
                int n_loaded = try_load_candidate(fe.path.string());
                if (n_loaded > 0) return n_loaded;
                continue;
            }
            candidates.push_back({static_cast<size_t>(hdr.pos), fe.path.string()});
        }

        if (candidates.empty()) return 0;
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.len > b.len; });

        for (const auto& cand : candidates) {
            int n_loaded = try_load_candidate(cand.path);
            if (n_loaded > 0) return n_loaded;
        }
        return 0;
    }

    bool save(Model& model, const std::vector<int>& tokens,
              const std::vector<uint64_t>& image_hashes = {},
              size_t min_advance_tokens = 0,
              bool skip_if_busy = false,
              bool scale_advance_with_len = true) const {
        if (dir_.empty() || tokens.empty()) return false;
        // With skip_if_busy, drop this save while the previous one is still writing, so the caller does not wait.
        if (skip_if_busy && model.has_pending_save()) return false;

        uint64_t mhash = compute_model_hash(model.info());

        // For automatic/unmarked checkpoints, scale the advance threshold with context length
        // (tokens / 8) so long contexts are not rewritten every min_advance_tokens. Explicit
        // cross-turn cache_control breakpoints pass `scale_advance_with_len = false` so a
        // reusable pre-volatile boundary advancing by >= min_advance_tokens is always persisted.
        const size_t eff_min_adv = (min_advance_tokens > 0)
            ? (scale_advance_with_len ? std::max(min_advance_tokens, tokens.size() / 8u) : min_advance_tokens)
            : 0u;
        if (eff_min_adv > 0) {
            size_t prev_len = longest_saved_prefix_within(mhash, tokens, image_hashes, eff_min_adv,
                                                          model.has_pending_save());
            if (prev_len > 0 && tokens.size() >= prev_len && (tokens.size() - prev_len) < eff_min_adv) {
                return false;
            }
        }

        std::string path = dir_ + "/" + token_prefix_filename(mhash, tokens, image_hashes);

        // Wait for the previous save, so its renamed .micache is visible to exists() and evict_lru().
        model.wait_pending_save();

        std::error_code ec;
        if (!std::filesystem::is_symlink(path, ec) && !ec &&
            std::filesystem::is_regular_file(path, ec) && !ec &&
            cache_file_matches(path, mhash, tokens, image_hashes)) {
            std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
            record_saved_ckpt(mhash, tokens, image_hashes, path);
            if (max_bytes_ > 0) evict_lru(max_bytes_, 0ull);
            return true;
        }
        if (max_bytes_ > 0) {
            const uint64_t est_new = estimate_checkpoint_bytes(model.info(), tokens.size(), image_hashes.size());
            evict_lru(max_bytes_, est_new);
        }
        bool ok = model.save_state_to_file(path, tokens, image_hashes);
        if (ok) {
            record_saved_ckpt(mhash, tokens, image_hashes, path);
            // If save completed synchronously (no pending background writer), prune now using actual size.
            if (max_bytes_ > 0 && !model.has_pending_save()) {
                evict_lru(max_bytes_, 0ull);
            }
        }
        return ok;
    }

    // Updates the file mtime of a prefix served from a RAM snapshot, so LRU eviction counts the use. No scan of dir_.
    bool touch_prefix(const Model& model, const std::vector<int>& tokens,
                      const std::vector<uint64_t>& image_hashes = {}) const {
        if (dir_.empty() || tokens.empty()) return false;
        const uint64_t mhash = compute_model_hash(model.info());
        const std::string path = dir_ + "/" + token_prefix_filename(mhash, tokens, image_hashes);
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) return false;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
        if (ec) return false;
        record_saved_ckpt(mhash, tokens, image_hashes, path);
        return true;
    }

private:
    struct SavedBranchCkpt {
        uint64_t model_hash = 0;
        size_t len = 0;
        uint64_t tok_hash = 0;
        size_t num_images = 0;
        uint64_t img_hash = 0;
        std::string path;
        std::chrono::steady_clock::time_point saved_at{};
    };

    void record_saved_ckpt(uint64_t mhash, const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes,
                           const std::string& path) const {
        if (tokens.empty()) return;
        const uint64_t th = fnv1a_64(tokens.data(), tokens.size() * sizeof(int));
        const uint64_t ih = image_hashes.empty()
            ? 0ull
            : fnv1a_64(image_hashes.data(), image_hashes.size() * sizeof(uint64_t));
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(ckpt_mtx_);
        saved_ckpts_.erase(
            std::remove_if(saved_ckpts_.begin(), saved_ckpts_.end(), [&](const SavedBranchCkpt& e) {
                return e.model_hash == mhash && e.len == tokens.size() && e.tok_hash == th &&
                       e.num_images == image_hashes.size() && e.img_hash == ih;
            }),
            saved_ckpts_.end());
        saved_ckpts_.push_back(SavedBranchCkpt{mhash, tokens.size(), th, image_hashes.size(), ih, path, now});
        constexpr size_t kMaxTrackedCkpts = 64;
        if (saved_ckpts_.size() > kMaxTrackedCkpts) {
            saved_ckpts_.erase(saved_ckpts_.begin(),
                               saved_ckpts_.begin() + static_cast<std::ptrdiff_t>(saved_ckpts_.size() - kMaxTrackedCkpts));
        }
    }

    size_t longest_saved_prefix_within(uint64_t mhash, const std::vector<int>& tokens,
                                       const std::vector<uint64_t>& image_hashes,
                                       size_t min_advance,
                                       bool save_in_flight = false) const {
        std::lock_guard<std::mutex> lk(ckpt_mtx_);
        if (saved_ckpts_.empty()) return 0;

        // Candidates are records whose length is in [tokens.size() - min_advance + 1, tokens.size()].
        std::vector<size_t> cands;
        for (size_t i = 0; i < saved_ckpts_.size(); ++i) {
            const auto& e = saved_ckpts_[i];
            if (e.model_hash != mhash) continue;
            if (e.len == 0 || e.len > tokens.size()) continue;
            if (tokens.size() - e.len >= min_advance) continue;
            if (e.num_images > image_hashes.size()) continue;
            cands.push_back(i);
        }
        if (cands.empty()) return 0;
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
            return saved_ckpts_[a].len > saved_ckpts_[b].len;
        });

        const auto now = std::chrono::steady_clock::now();
        std::vector<size_t> stale_indices;
        size_t best_len = 0;
        for (size_t idx : cands) {
            const auto& e = saved_ckpts_[idx];
            // The file must still exist, except that a record under 10 s old is trusted while a save is in flight.
            std::error_code ec;
            const bool exists_on_disk = !e.path.empty() && std::filesystem::exists(e.path, ec);
            const bool recent_async = save_in_flight && (now >= e.saved_at) &&
                                      ((now - e.saved_at) < std::chrono::seconds(10));
            if (!exists_on_disk && !recent_async) {
                stale_indices.push_back(idx);
                continue;
            }
            if (e.num_images > 0) {
                uint64_t ih = fnv1a_64(image_hashes.data(), e.num_images * sizeof(uint64_t));
                if (ih != e.img_hash) continue;
            }
            uint64_t th = fnv1a_64(tokens.data(), e.len * sizeof(int));
            if (th == e.tok_hash) {
                if (exists_on_disk) {
                    std::error_code tec;
                    std::filesystem::last_write_time(e.path, std::filesystem::file_time_type::clock::now(), tec);
                }
                best_len = e.len;
                break;
            }
        }
        if (!stale_indices.empty()) {
            std::sort(stale_indices.begin(), stale_indices.end(), std::greater<size_t>());
            for (size_t idx : stale_indices) {
                saved_ckpts_.erase(saved_ckpts_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
        return best_len;
    }
    static bool parse_filename_len_hint(const std::string& fname, size_t& out_len) {
        // Expected format: "<16-hex>_<len>.micache"
        const std::string suffix = ".micache";
        if (fname.size() < suffix.size() + 18 ||
            fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) != 0) {
            return false;
        }
        const size_t dot = fname.size() - suffix.size();
        const size_t us = fname.rfind('_', dot);
        if (us != 16u || us + 1 >= dot) return false;
        for (size_t i = 0; i < 16u; ++i) {
            char c = fname[i];
            const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
        }
        size_t val = 0;
        for (size_t i = us + 1; i < dot; ++i) {
            char c = fname[i];
            if (c < '0' || c > '9') return false;
            if (val > (SIZE_MAX - static_cast<size_t>(c - '0')) / 10u) return false;
            val = val * 10u + static_cast<size_t>(c - '0');
        }
        out_len = val;
        return true;
    }

    static bool cache_file_matches(const std::string& path, uint64_t want_hash,
                                   const std::vector<int>& tokens,
                                   const std::vector<uint64_t>& image_hashes) {
        std::error_code sec;
        if (std::filesystem::is_symlink(path, sec) || sec ||
            !std::filesystem::is_regular_file(path, sec) || sec) {
            return false;
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.seekg(0, std::ios::end);
        const std::streamoff end_off = ifs.tellg();
        if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(end_off);
        ifs.seekg(0, std::ios::beg);
        PrefixCacheHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs) return false;

        bool is_v2_meta = false, is_aligned16 = false;
        if (!parse_micache_header(hdr, is_v2_meta, is_aligned16)) return false;
        const bool is_v3 = is_micache_v3(hdr);
        if (!image_hashes.empty() && !is_v2_meta) return false;
        if (hdr.model_hash != want_hash || hdr.pos != tokens.size()) return false;

        uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
        uint64_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;
        if (cursor > fsz) return false;

        std::vector<int> cached_ids(hdr.pos);
        ifs.read(reinterpret_cast<char*>(cached_ids.data()), static_cast<std::streamsize>(tok_bytes));
        if (!ifs) return false;
        if (std::memcmp(cached_ids.data(), tokens.data(), static_cast<size_t>(tok_bytes)) != 0) return false;

        MultimodalCacheMeta meta{};
        std::vector<uint64_t> cached_imgs;
        if (is_v2_meta) {
            if (fsz - cursor < sizeof(MultimodalCacheMeta)) return false;
            ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
            cursor += sizeof(meta);
            if (!ifs || meta.num_images != image_hashes.size()) return false;
            uint64_t img_bytes = static_cast<uint64_t>(meta.num_images) * sizeof(uint64_t);
            if (fsz - cursor < img_bytes) return false;
            if (meta.num_images > 0) {
                cached_imgs.resize(meta.num_images);
                ifs.read(reinterpret_cast<char*>(cached_imgs.data()), static_cast<std::streamsize>(img_bytes));
                if (!ifs) return false;
                if (!std::equal(cached_imgs.begin(), cached_imgs.end(), image_hashes.begin())) return false;
            }
            cursor += img_bytes;
        }
        MicacheV3Ext ext{};
        if (is_v3) {
            if (fsz - cursor < sizeof(MicacheV3Ext)) return false;
            ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
            cursor += sizeof(ext);
            if (!ifs || (ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) return false;
        }
        if (is_aligned16) {
            cursor = micache_align16(cursor);
            if (cursor > fsz) return false;
        }

        if (hdr.state_bytes != (fsz - cursor)) return false;

        // Verify MICACHE3 payload integrity so a corrupted on-disk checkpoint is overwritten rather than kept forever.
        if (is_v3) {
            ifs.close();
            int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd < 0) return false;
            set_fd_nocache(fd);
            const uint64_t seed = compute_micache_v3_header_seed(
                hdr, ext,
                cached_ids.data(), static_cast<size_t>(tok_bytes),
                meta,
                cached_imgs.empty() ? nullptr : cached_imgs.data(),
                cached_imgs.size() * sizeof(uint64_t));
            MicacheFastHasher hasher(seed);
            std::vector<uint8_t> chunk(std::min<size_t>(4u << 20u, static_cast<size_t>(hdr.state_bytes)));
            uint64_t off = cursor;
            uint64_t rem = hdr.state_bytes;
            bool ok = true;
            while (rem > 0u) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
                size_t got = 0;
                while (got < want) {
                    const ssize_t r = ::pread(fd, chunk.data() + got, want - got, static_cast<off_t>(off + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) { ok = false; break; }
                    got += static_cast<size_t>(r);
                }
                if (!ok) break;
                hasher.update(chunk.data(), want);
                off += want;
                rem -= want;
            }
            ::close(fd);
            if (!ok || hasher.finalize() != ext.payload_hash) return false;
        }

        return true;
    }
    static uint64_t estimate_checkpoint_bytes(const ModelInfo& info, size_t n_tokens, size_t n_images) {
        // Estimates the size of an incoming .micache, so evict_lru can free room before the write.
        uint64_t hdr_meta = sizeof(PrefixCacheHeader) + sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext) +
                            static_cast<uint64_t>(n_tokens) * sizeof(int) +
                            static_cast<uint64_t>(n_images) * sizeof(uint64_t) + 16ull;
        // Fixed state (2 MiB per layer, or 128 MiB when the layer count is unknown) plus a per-token KV estimate.
        uint64_t per_tok_kv = 36ull * 1024ull; // 8-bit KV at 64 layers; scaled by num_layers / 64 below
        if (info.quant_desc.find("KV16") != std::string::npos || info.quant_desc.find("FP16 KV") != std::string::npos) {
            per_tok_kv = 68ull * 1024ull;
        } else if (info.quant_desc.find("KV4") != std::string::npos) {
            per_tok_kv = 20ull * 1024ull;
        }
        if (info.num_layers > 0 && info.num_layers != 64) {
            per_tok_kv = std::max<uint64_t>(4096ull, (per_tok_kv * static_cast<uint64_t>(info.num_layers)) / 64ull);
        }
        const uint64_t fixed_state = (info.num_layers > 0)
            ? (static_cast<uint64_t>(info.num_layers) * 2ull * 1024ull * 1024ull)
            : (128ull * 1024ull * 1024ull);
        return hdr_meta + fixed_state + static_cast<uint64_t>(n_tokens) * per_tok_kv;
    }
    // Temp files this cache writes: "<name>.micache.<pid>.<seq>.tmp" and "<name>.micache.tmp.<pid>".
    // Other programs' .tmp files in the same directory are not ours to delete.
    static bool is_tmp_cache_file(const std::filesystem::path& p) {
        const std::string fn = p.filename().string();
        const size_t at = fn.find(".micache.");
        if (at == std::string::npos) return false;
        return p.extension() == ".tmp" || fn.find(".tmp.", at) != std::string::npos;
    }

    struct DirFlock {
        int fd = -1;
        explicit DirFlock(const std::string& dir) {
            if (dir.empty()) return;
            const std::string lock_path = dir + "/.micache.lock";
            fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
            if (fd >= 0) {
                while (::flock(fd, LOCK_EX) != 0) {
                    if (errno == EINTR) continue;
                    ::close(fd);
                    fd = -1;
                    break;
                }
            }
        }
        ~DirFlock() {
            if (fd >= 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
        DirFlock(const DirFlock&) = delete;
        DirFlock& operator=(const DirFlock&) = delete;
    };

    void reap_stale_tmp(std::chrono::seconds min_age) const {
        if (dir_.empty()) return;
        DirFlock lock(dir_);
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        for (const auto& e : std::filesystem::directory_iterator(dir_, ec)) {
            if (!e.is_regular_file(ec)) continue;
            if (!is_tmp_cache_file(e.path())) continue;
            auto mt = e.last_write_time(ec);
            if (ec) { ec.clear(); continue; }
            if (now > mt && (now - mt) >= min_age) {
                std::filesystem::remove(e.path(), ec);
                ec.clear();
            }
        }
    }

    void evict_lru(uint64_t max_bytes, uint64_t incoming_bytes = 0ull) const {
        if (dir_.empty()) return;
        DirFlock lock(dir_);
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        constexpr auto kStaleTmpAge = std::chrono::seconds(60);
        struct Entry { std::filesystem::path p; std::filesystem::file_time_type mtime; uint64_t sz; };
        std::vector<Entry> items;
        uint64_t total = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir_, ec)) {
            if (!e.is_regular_file(ec)) continue;
            uint64_t sz = e.file_size(ec);
            if (ec) { ec.clear(); continue; }
            if (is_tmp_cache_file(e.path())) {
                // Delete temp files older than 60 s, which a crashed save left behind. A newer one belongs
                // to a save in flight: it counts toward the cap and is kept.
                auto mt = e.last_write_time(ec);
                if (!ec && now > mt && (now - mt) >= kStaleTmpAge) {
                    std::filesystem::remove(e.path(), ec);
                    ec.clear();
                    continue;
                }
                ec.clear();
                total += sz;
                continue;
            }
            if (e.path().extension() != ".micache") continue;
            auto mt = e.last_write_time(ec);
            if (ec) { ec.clear(); continue; }
            items.push_back({e.path(), mt, sz});
            total += sz;
        }
        const uint64_t budget = (incoming_bytes >= max_bytes) ? 0ull : (max_bytes - incoming_bytes);
        // When making room for an incoming save (`incoming_bytes > 0`), every old file may be removed, so disk
        // use stays within `max_bytes`. When pruning after a save (`incoming_bytes == 0`), the newest file is kept.
        const size_t min_keep = (incoming_bytes > 0ull) ? 0u : 1u;
        if (total <= budget || items.size() <= min_keep) return;
        std::sort(items.begin(), items.end(), [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
        for (size_t i = 0; i + min_keep < items.size() && total > budget; ++i) {
            std::filesystem::remove(items[i].p, ec);
            if (!ec) {
                total = (total >= items[i].sz) ? (total - items[i].sz) : 0;
            } else {
                ec.clear();
            }
        }
    }

    std::string dir_;
    uint64_t max_bytes_ = kDefaultMaxBytes;
    mutable std::mutex ckpt_mtx_;
    mutable std::vector<SavedBranchCkpt> saved_ckpts_;
};

} // namespace mi
