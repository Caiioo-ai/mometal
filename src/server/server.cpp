#include "server.hpp"
#include "api_schemas.hpp"
#include "http_codec.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "state_bank.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#define MOMETAL_USE_KQUEUE 1
#include <sys/event.h>
#endif
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mi {

namespace {


using namespace server_detail;

struct PrefixRestoreResult {
    int start_idx = 0;
    size_t reused_images = 0;
    double restore_ms = 0.0;
    const char* src = "none";
    bool exact_live = false;
};

struct ResolvedImagesState {
    std::vector<ImageUrlKey> keys;
    std::vector<uint64_t> hashes;
    std::vector<bool> meta_known;
    std::vector<EncodedImage> encoded;
    std::vector<bool> has_encoded;
    bool all_meta_known = true;
};

// Looks up cached image metadata without holding infer_mtx. An image whose hash and token count are
// known does not have to be encoded again when its tokens are inside a reused prefix.
void pre_resolve_cached_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs
) {
    const size_t n = pending_images.size();
    rs.keys.resize(n);
    rs.hashes.assign(n, 0);
    rs.meta_known.assign(n, false);
    rs.encoded.resize(n);
    rs.has_encoded.assign(n, false);
    rs.all_meta_known = true;
    for (size_t i = 0; i < n; ++i) {
        rs.keys[i] = compute_image_url_key(pending_images[i].url);
        uint64_t ch = 0;
        int ntoks = 0;
        if (st.lookup_image_meta(rs.keys[i], ch, ntoks)) {
            rs.hashes[i] = ch;
            rs.meta_known[i] = true;
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = ntoks;
        } else {
            rs.all_meta_known = false;
        }
    }
}

// Encodes only the images whose metadata is not cached. The caller must hold infer_mtx when !rs.all_meta_known.
bool encode_missing_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    if (pending_images.empty() || rs.all_meta_known) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    const size_t max_tokens = static_cast<size_t>(st.model.info().max_seq_len);
    size_t new_tokens = 0;
    for (size_t i = 0; i < pending_images.size(); ++i) {
        if (rs.meta_known[i]) continue;
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            // Stop as soon as the images alone cannot fit, instead of encoding the rest first.
            new_tokens += static_cast<size_t>(enc_img.num_tokens());
            if (new_tokens > max_tokens) {
                err_msg = "Images need more than max_seq_len (" + std::to_string(max_tokens) + ") tokens";
                return false;
            }
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = enc_img.num_tokens();
            rs.hashes[i] = enc_img.content_hash;
            rs.meta_known[i] = true;
            rs.encoded[i] = std::move(enc_img);
            rs.has_encoded[i] = true;
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    rs.all_meta_known = true;
    return true;
}

// Builds EncodedImages only for images [reused_images, N). Images inside the reused prefix are not encoded.
bool materialize_uncached_images(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    ResolvedImagesState& rs,
    size_t reused_images,
    std::vector<EncodedImage>& new_images,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    new_images.clear();
    if (reused_images >= pending_images.size()) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    new_images.reserve(pending_images.size() - reused_images);
    for (size_t i = reused_images; i < pending_images.size(); ++i) {
        if (rs.has_encoded[i]) {
            new_images.push_back(std::move(rs.encoded[i]));
            rs.has_encoded[i] = false;
            continue;
        }
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            new_images.push_back(std::move(enc_img));
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    return true;
}

// Restores the longest matching prefix: the live model state first, then the RAM snapshots, then the disk cache.
// With `allow_exact_match` (/prewarm), a state that already covers the whole prompt is accepted too.
PrefixRestoreResult restore_prefix_state(
    ServerState& st,
    const std::vector<int>& prompt_ids,
    const std::vector<uint64_t>& req_image_hashes,
    bool allow_exact_match,
    bool& model_dirty
) {
    PrefixRestoreResult out{};
    const bool live_synced = !st.state_tokens.empty() &&
                             st.state_tokens.size() == static_cast<size_t>(st.model.position());

    if (allow_exact_match && live_synced &&
        st.state_tokens.size() == prompt_ids.size() &&
        std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
        req_image_hashes == st.state_image_hashes) {
        out.start_idx = static_cast<int>(prompt_ids.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        out.exact_live = true;
        return out;
    }

    auto live_img_spans_valid = [&](size_t prefix_len) -> bool {
        const int img_tok = st.model.image_token_id();
        if (img_tok < 0 || (req_image_hashes.empty() && st.state_image_hashes.empty())) return true;
        if (prefix_len > 0 && prefix_len < prompt_ids.size() &&
            prompt_ids[prefix_len - 1] == img_tok && prompt_ids[prefix_len] == img_tok) {
            return false; // the cut would split an <|image_pad|> span
        }
        size_t spans = 0;
        for (size_t k = 0; k < prefix_len; ++k) {
            if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) ++spans;
        }
        return spans == st.state_image_hashes.size();
    };

    const bool can_reuse = live_synced &&
                           prompt_ids.size() > st.state_tokens.size() &&
                           std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
                           req_image_hashes.size() >= st.state_image_hashes.size() &&
                           std::equal(st.state_image_hashes.begin(), st.state_image_hashes.end(),
                                      req_image_hashes.begin()) &&
                           live_img_spans_valid(st.state_tokens.size());

    model_dirty = true;
    if (can_reuse) {
        out.start_idx = static_cast<int>(st.state_tokens.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    // The restore calls match only states shorter than the probe. A -1 sentinel lets a full-length state match.
    std::vector<int> sentinel_probe;
    const std::vector<int>* probe_ids = &prompt_ids;
    if (allow_exact_match) {
        sentinel_probe = prompt_ids;
        sentinel_probe.push_back(-1);
        probe_ids = &sentinel_probe;
    }

    // 1) RAM snapshots, before the reset and the disk cache
    bool ram_hit = false;
    if (probe_ids->size() >= 2) {
        auto tr0 = std::chrono::steady_clock::now();
        std::vector<int> restored;
        std::vector<uint64_t> restored_imgs;
        int n_ram = st.model.restore_best_ram_snapshot(*probe_ids, restored,
                                                       req_image_hashes, &restored_imgs);
        const bool len_ok = allow_exact_match
            ? (static_cast<size_t>(n_ram) <= prompt_ids.size())
            : (static_cast<size_t>(n_ram) < prompt_ids.size());
        if (n_ram > 0 && len_ok &&
            restored.size() == static_cast<size_t>(n_ram) &&
            static_cast<int>(restored.size()) == st.model.position()) {
            out.restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tr0).count();
            st.state_tokens = std::move(restored);
            st.state_image_hashes = std::move(restored_imgs);
            out.reused_images = st.state_image_hashes.size();
            out.start_idx = n_ram;
            out.src = "ram";
            ram_hit = true;
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (st.disk_cache.enabled()) {
                st.disk_cache.touch_prefix(st.model, st.state_tokens, st.state_image_hashes);
            }
        }
    }

    // 2) Otherwise reset, then try the disk prefix cache if it is enabled
    if (!ram_hit) {
        st.model.reset();
        st.state_tokens.clear();
        st.state_image_hashes.clear();
        st.cached_position.store(0, std::memory_order_relaxed);
        if (st.disk_cache.enabled()) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            std::vector<uint64_t> restored_imgs;
            int n_rest = st.disk_cache.try_restore(st.model, *probe_ids, restored,
                                                   req_image_hashes, &restored_imgs);
            const bool len_ok = allow_exact_match
                ? (static_cast<size_t>(n_rest) <= prompt_ids.size())
                : (static_cast<size_t>(n_rest) < prompt_ids.size());
            if (n_rest > 0 && len_ok &&
                restored.size() == static_cast<size_t>(n_rest) &&
                static_cast<int>(restored.size()) == st.model.position()) {
                out.restore_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
                st.state_tokens = std::move(restored);
                st.state_image_hashes = std::move(restored_imgs);
                out.reused_images = st.state_image_hashes.size();
                out.start_idx = n_rest;
                out.src = "disk";
                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            } else if (n_rest > 0 || st.model.position() != 0) {
                st.model.reset();
                st.cached_position.store(0, std::memory_order_relaxed);
            }
        }
    }
    return out;
}

bool is_mid_image_cut(const std::vector<int>& prompt_ids, int img_tok, int pos) {
    return img_tok >= 0 && pos > 0 && pos < static_cast<int>(prompt_ids.size()) &&
           prompt_ids[static_cast<size_t>(pos - 1)] == img_tok &&
           prompt_ids[static_cast<size_t>(pos)] == img_tok;
}

size_t count_images_in_span(const std::vector<int>& prompt_ids,
                            const std::vector<uint64_t>& req_image_hashes,
                            int img_tok, int from, int to) {
    if (req_image_hashes.empty() || img_tok < 0) return 0;
    size_t cnt = 0;
    for (int k = from; k < to; ++k) {
        if (prompt_ids[static_cast<size_t>(k)] == img_tok &&
            (k == from || prompt_ids[static_cast<size_t>(k - 1)] != img_tok)) {
            ++cnt;
        }
    }
    return cnt;
}

const float* run_prefill_segment(Model& model, const int* toks, int n,
                                 std::vector<EncodedImage>& new_images,
                                 size_t img_off, size_t img_cnt,
                                 int* out_am, StepStats* stats) {
    if (img_cnt > 0 && img_off < new_images.size()) {
        size_t avail = std::min(img_cnt, new_images.size() - img_off);
        std::vector<EncodedImage> seg_imgs;
        seg_imgs.reserve(avail);
        for (size_t k = 0; k < avail; ++k) seg_imgs.push_back(std::move(new_images[img_off + k]));
        return model.forward_multimodal(toks, n, seg_imgs, out_am, stats);
    }
    return model.forward(toks, n, out_am, stats);
}

// Text of the exception being handled. Metal and CoreML can throw Objective-C exceptions, which are not std::exception.
std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "unknown error";
    }
}

// After a failure part-way through a request the model state no longer matches st.state_tokens: start from empty.
void reset_model_state(ServerState& st) {
    st.model.reset();
    st.model.clear_ram_snapshots();
    st.state_tokens.clear();
    st.state_image_hashes.clear();
    st.cached_position.store(0, std::memory_order_relaxed);
}

// Result of a prewarm. Filled in under infer_mtx; serialized and sent after infer_mtx is released.
struct PrewarmOutcome {
    bool is_error = false;
    int err_status = 500;
    const char* err_status_text = "Internal Server Error";
    const char* err_anth_type = "api_error";
    const char* err_oai_code = nullptr;
    std::string err_msg;
    const char* status = "preempted";
    int prefilled = 0;
    int cached = 0;
    int position = 0;

    static PrewarmOutcome done(const char* status, int prefilled, int cached, int position) {
        PrewarmOutcome o;
        o.status = status;
        o.prefilled = prefilled;
        o.cached = cached;
        o.position = position;
        return o;
    }
    static PrewarmOutcome error(int status, const char* status_text, const char* anth_type, std::string msg,
                                const char* oai_code = nullptr) {
        PrewarmOutcome o;
        o.is_error = true;
        o.err_status = status;
        o.err_status_text = status_text;
        o.err_anth_type = anth_type;
        o.err_oai_code = oai_code;
        o.err_msg = std::move(msg);
        return o;
    }
    static PrewarmOutcome bad_request(std::string msg, const char* oai_code = nullptr) {
        return error(400, "Bad Request", "invalid_request_error", std::move(msg), oai_code);
    }
};

struct PrewarmCut {
    int pos = 0;
    int pin_priority = 1;
};

// RAM snapshot positions for a prewarm that resumes at start_idx, in ascending order: sys_prefix_len with
// pin_priority=2, cache breakpoints with 1. Cuts under 64 tokens apart are merged; at most 3 are kept, to limit
// slot use.
std::vector<PrewarmCut> plan_prewarm_cuts(size_t sys_prefix_len, const std::vector<size_t>& cache_breakpoints,
                                          size_t prompt_len, int start_idx) {
    std::vector<PrewarmCut> raw_cuts;
    if (sys_prefix_len >= 128 && sys_prefix_len < prompt_len &&
        static_cast<int>(sys_prefix_len) > start_idx) {
        raw_cuts.push_back(PrewarmCut{static_cast<int>(sys_prefix_len), 2});
    }
    for (size_t bp : cache_breakpoints) {
        if (bp >= 16 && bp < prompt_len && static_cast<int>(bp) > start_idx) {
            raw_cuts.push_back(PrewarmCut{static_cast<int>(bp), 1});
        }
    }
    std::sort(raw_cuts.begin(), raw_cuts.end(),
              [](const PrewarmCut& a, const PrewarmCut& b) { return a.pos < b.pos; });
    std::vector<PrewarmCut> cut_positions;
    for (const auto& c : raw_cuts) {
        if (!cut_positions.empty() && c.pos == cut_positions.back().pos) {
            cut_positions.back().pin_priority = std::max(cut_positions.back().pin_priority, c.pin_priority);
        } else if (!cut_positions.empty() && (c.pos - cut_positions.back().pos) < 64) {
            if (c.pin_priority > cut_positions.back().pin_priority) cut_positions.back() = c;
        } else {
            cut_positions.push_back(c);
        }
    }
    if (cut_positions.size() > 3) {
        std::vector<PrewarmCut> trimmed;
        trimmed.push_back(cut_positions.front());
        trimmed.push_back(cut_positions[cut_positions.size() - 2]);
        trimmed.push_back(cut_positions.back());
        cut_positions = std::move(trimmed);
    }
    return cut_positions;
}

// Handles POST /v1/messages/prewarm (Anthropic) and POST /v1/prewarm (OpenAI). Prefills the prompt in 256-token
// chunks and stops when an inference request is waiting, the client disconnects or shutdown begins.
// The prefix reached, whole or partial, stays as the live state and is saved as a RAM snapshot.
void handle_prewarm_request(ServerState& st, int fd, const std::string& body, bool is_anthropic,
                            bool client_keep_alive, const std::string& cors, bool resp_keep_alive,
                            bool& out_conn_ok) {
    out_conn_ok = true;
    auto send_err = [&](int status, const char* status_text, const char* anth_type, const std::string& msg) {
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, resp_keep_alive);
    };

    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_err(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!req.is_object()) {
        send_err(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    std::string effort = "none";
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    std::string parse_err;

    if (is_anthropic) {
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err, /*allow_empty_messages=*/true)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    } else {
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/true, st.cfg.default_effort)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    }

    // add_generation_prompt defaults to false, so the prewarmed state is a prefix both of the generation
    // request that follows and of a request with more messages appended.
    bool add_gen_prompt = false;
    if (req.contains("add_generation_prompt") && req["add_generation_prompt"].is_bool()) {
        add_gen_prompt = req["add_generation_prompt"].as_bool();
    }

    auto send_prewarm_ok = [&](const char* status, int prefilled_tokens, int cached_tokens, int position) {
        Json::Object resp;
        resp["status"] = status;
        resp["prefilled_tokens"] = static_cast<int64_t>(prefilled_tokens);
        resp["cached_tokens"] = static_cast<int64_t>(cached_tokens);
        resp["position"] = static_cast<int64_t>(position);
        out_conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
    };

    auto should_cancel = [&]() -> bool {
        return st.urgent_requests.load(std::memory_order_acquire) > 0 ||
               is_client_disconnected(fd, client_keep_alive) ||
               g_shutdown_requested.load(std::memory_order_relaxed);
    };

    // Return before taking infer_mtx if an inference request is already waiting or the client has gone.
    if (should_cancel()) {
        send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
        return;
    }

    // Resolve cached image metadata and tokenize outside infer_mtx, so both can overlap another request's GPU work.
    ResolvedImagesState img_state;
    pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);

    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    const bool pre_tokenized = pending_images.empty() || img_state.all_meta_known;
    if (pre_tokenized) {
        pre_prompt_ids = encode_chat_cached(
            st, msgs, add_gen_prompt, effort, tools_json, &pre_sys_prefix_len,
            system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        if (pre_prompt_ids.empty()) {
            send_err(400, "Bad Request", "invalid_request_error", "empty prewarm prompt");
            return;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_error_response(fd, is_anthropic, 400, "Bad Request", "invalid_request_error",
                                "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                                ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")",
                                cors, resp_keep_alive, "context_length_exceeded");
            return;
        }
        if (should_cancel()) {
            send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
            return;
        }
    }

    // Runs under infer_mtx. model_dirty is true while st.model and st.state_tokens may disagree.
    auto prewarm_locked = [&](bool& model_dirty) -> PrewarmOutcome {
        double vis_ms = 0.0;
        std::string img_err;
        bool img_cancelled = false;
        if (!encode_missing_image_meta(st, pending_images, msgs, img_state,
                                       vis_ms, img_err, should_cancel, &img_cancelled)) {
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, 0, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        size_t sys_prefix_len = pre_sys_prefix_len;
        std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
        std::vector<int> prompt_ids;
        if (pre_tokenized) {
            prompt_ids = std::move(pre_prompt_ids);
        } else {
            prompt_ids = encode_chat_cached(
                st, msgs, add_gen_prompt, effort, tools_json, &sys_prefix_len,
                system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
            if (prompt_ids.empty()) return PrewarmOutcome::bad_request("empty prewarm prompt");
            if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                return PrewarmOutcome::bad_request(
                    "Prompt length (" + std::to_string(prompt_ids.size()) +
                    ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")",
                    "context_length_exceeded");
            }
        }

        const auto& req_image_hashes = img_state.hashes;
        const bool live_synced = !st.state_tokens.empty() &&
                                 st.state_tokens.size() == static_cast<size_t>(st.model.position());

        // If prompt_ids equals the live state or is a prefix of it, keep the live state: a prewarm
        // that arrives late must not roll back a longer conversation.
        if (live_synced &&
            prompt_ids.size() <= st.state_tokens.size() &&
            std::equal(prompt_ids.begin(), prompt_ids.end(), st.state_tokens.begin()) &&
            req_image_hashes.size() <= st.state_image_hashes.size() &&
            std::equal(req_image_hashes.begin(), req_image_hashes.end(), st.state_image_hashes.begin())) {
            if (prompt_ids.size() == st.state_tokens.size() && st.state_tokens.size() >= 16) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            return PrewarmOutcome::done("prewarmed", 0, static_cast<int>(prompt_ids.size()), st.model.position());
        }

        // Save the live state as a RAM snapshot (pin_priority=1) before switching branches.
        if (live_synced && st.state_tokens.size() >= 32) {
            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
        }

        auto t0 = std::chrono::steady_clock::now();
        PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                      /*allow_exact_match=*/true, model_dirty);
        const int start_idx = pr.start_idx;
        const size_t reused_images = pr.reused_images;
        const char* restore_src = pr.src;

        if (start_idx == static_cast<int>(prompt_ids.size())) {
            if (st.state_tokens.size() >= 16 &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            return PrewarmOutcome::done("prewarmed", 0, start_idx, start_idx);
        }

        std::vector<EncodedImage> new_images;
        if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                         new_images, vis_ms, img_err, should_cancel, &img_cancelled)) {
            // restore_prefix_state left st.model and state_tokens consistent at start_idx.
            model_dirty = false;
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, start_idx, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        const int img_tok = st.model.image_token_id();
        const std::vector<PrewarmCut> cut_positions =
            plan_prewarm_cuts(sys_prefix_len, cache_breakpoints, prompt_ids.size(), start_idx);

        // The model polls should_cancel during prefill; the loop checks it between chunks.
        st.model.set_prefill_cancel_check(should_cancel);

        constexpr int PREWARM_CHUNK_TOKS = 256;
        const int target_end = static_cast<int>(prompt_ids.size());
        int cur_pos = start_idx;
        size_t img_cursor = 0;
        size_t next_cut_idx = 0;
        bool preempted = false;

        while (cur_pos < target_end) {
            if (should_cancel()) {
                preempted = true;
                break;
            }
            while (next_cut_idx < cut_positions.size() && cut_positions[next_cut_idx].pos <= cur_pos) {
                ++next_cut_idx;
            }
            int seg_limit = (next_cut_idx < cut_positions.size()) ? cut_positions[next_cut_idx].pos : target_end;
            int chunk_end = std::min(seg_limit, cur_pos + PREWARM_CHUNK_TOKS);
            // Do not end a chunk inside a run of image tokens.
            if (img_tok >= 0 && chunk_end < target_end &&
                prompt_ids[static_cast<size_t>(chunk_end)] == img_tok &&
                prompt_ids[static_cast<size_t>(chunk_end - 1)] == img_tok) {
                while (chunk_end < target_end && prompt_ids[static_cast<size_t>(chunk_end)] == img_tok) {
                    ++chunk_end;
                }
            }

            StepStats seg_stats{};
            const size_t chunk_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, chunk_end);
            run_prefill_segment(st.model, prompt_ids.data() + cur_pos, chunk_end - cur_pos,
                                new_images, img_cursor, chunk_imgs, nullptr, &seg_stats);

            const int actual_pos = std::clamp(st.model.position(), cur_pos, chunk_end);
            if (st.model.was_prefill_cancelled() || actual_pos < chunk_end) {
                cur_pos = actual_pos;
                preempted = true;
                break;
            }
            cur_pos = chunk_end;
            img_cursor += chunk_imgs;

            if (next_cut_idx < cut_positions.size() && cur_pos == cut_positions[next_cut_idx].pos) {
                std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                const size_t n_hashes = std::min(req_image_hashes.size(),
                                                 reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, cur_pos));
                std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                if (cur_pos == st.model.position()) {
                    st.model.save_ram_snapshot(seg_toks, seg_hashes, cut_positions[next_cut_idx].pin_priority);
                }
                ++next_cut_idx;
            }
        }

        // Keep the prefix reached, whole or partial, as the live state and a RAM snapshot
        // (pin_priority=1). A cut inside an image span is not kept; the state is reset.
        const int final_pos = std::clamp(cur_pos, 0, target_end);
        int saved_pos = 0;
        int reported_cached = start_idx;
        if (is_mid_image_cut(prompt_ids, img_tok, final_pos)) {
            st.model.reset();
            st.state_tokens.clear();
            st.state_image_hashes.clear();
            st.cached_position.store(0, std::memory_order_relaxed);
            model_dirty = false;
            reported_cached = 0;
        } else {
            const size_t final_imgs = std::min(req_image_hashes.size(),
                                               reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, final_pos));
            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + final_pos);
            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + final_imgs);
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (final_pos >= 16 && final_pos == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            saved_pos = final_pos;
        }

        const int prefilled = std::max(0, saved_pos - reported_cached);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[prewarm] %s prompt=%zu (cached=%d[%s], prefilled=%d, pos=%d, api=%s, %.1f ms)\n",
                     preempted ? "preempted" : "prewarmed",
                     prompt_ids.size(), reported_cached, restore_src, prefilled, saved_pos,
                     is_anthropic ? "anthropic" : "openai", ms);
        std::fflush(stderr);

        return PrewarmOutcome::done(preempted ? "preempted" : "prewarmed", prefilled, reported_cached, saved_pos);
    };

    PrewarmOutcome outcome;
    {
        std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
        struct PrewarmGuards {
            ServerState& st;
            ~PrewarmGuards() {
                st.model.set_prefill_cancel_check({});
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } guards{st};

        // Check again once the lock is held, so a request that arrived in the meantime is not delayed.
        if (should_cancel()) {
            outcome = PrewarmOutcome::done("preempted", 0, 0, st.model.position());
        } else {
            bool model_dirty = false;
            try {
                outcome = prewarm_locked(model_dirty);
            } catch (...) {
                if (model_dirty) reset_model_state(st);
                outcome = PrewarmOutcome::error(500, "Internal Server Error", "api_error", current_exception_message());
            }
        }
    } // infer_lk is released here, before JSON serialization and the blocking send()

    if (outcome.is_error) {
        send_error_response(fd, is_anthropic, outcome.err_status, outcome.err_status_text,
                            outcome.err_anth_type, outcome.err_msg, cors,
                            resp_keep_alive && outcome.err_status >= 400 && outcome.err_status < 500,
                            outcome.err_oai_code);
    } else {
        send_prewarm_ok(outcome.status, outcome.prefilled, outcome.cached, outcome.position);
    }
}

// GET or HEAD /health
bool handle_health(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object obj;
    obj["status"] = "ok";
    obj["arch"] = st.model.info().arch;
    obj["model"] = st.model_id;
    obj["max_seq_len"] = static_cast<int64_t>(st.model.info().max_seq_len);
    obj["position"] = st.cached_position.load(std::memory_order_relaxed);
    return send_json_response(fd, 200, "OK", Json(std::move(obj)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// GET or HEAD /v1/models
bool handle_models(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object m;
    m["id"] = st.model_id;
    m["object"] = "model";
    m["owned_by"] = "mometal";
    m["context_length"] = static_cast<int64_t>(st.model.info().max_seq_len);
    m["max_model_len"] = static_cast<int64_t>(st.model.info().max_seq_len);
    Json::Array data;
    data.push_back(Json(std::move(m)));
    Json::Object resp;
    resp["object"] = "list";
    resp["data"] = std::move(data);
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// POST /v1/messages/count_tokens. Does not take infer_mtx; images are sized from their dimensions, not encoded.
bool handle_count_tokens(ServerState& st, int fd, std::string& body, const std::string& cors, bool keep_alive) {
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        return send_json_response(fd, 400, "Bad Request",
                                  make_anthropic_error_json(std::string("Invalid JSON: ") + ex.what()), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json("JSON body must be an object"),
                                  cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    std::vector<ChatMessage> cnt_msgs;
    std::vector<PendingImageRef> cnt_imgs;
    std::vector<std::string> cnt_tools;
    std::vector<size_t> cnt_tool_bps;
    std::string cnt_effort;
    bool cnt_suppress_tools = false;
    std::string cnt_err;
    if (!parse_anthropic_messages_payload(req, cnt_msgs, cnt_imgs, cnt_tools, cnt_tool_bps, cnt_effort, cnt_suppress_tools, cnt_err)) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json(cnt_err), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    if (!cnt_imgs.empty()) {
        if (!st.model.has_vision()) {
            return send_json_response(fd, 400, "Bad Request",
                                      make_anthropic_error_json("Model does not support image inputs"), cors,
                                      /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
        ResolvedImagesState cnt_img_state;
        pre_resolve_cached_image_meta(st, cnt_imgs, cnt_msgs, cnt_img_state);
        if (!cnt_img_state.all_meta_known) {
            // The token count comes from the image dimensions: no infer_mtx and no image encoding.
            for (size_t i = 0; i < cnt_imgs.size(); ++i) {
                if (cnt_img_state.meta_known[i]) continue;
                try {
                    int n_toks = st.model.count_image_tokens_url(cnt_imgs[i].url);
                    cnt_msgs[cnt_imgs[i].msg_idx].parts[cnt_imgs[i].part_idx].image_tokens = n_toks;
                } catch (const std::exception& ex) {
                    return send_json_response(fd, 400, "Bad Request",
                                              make_anthropic_error_json(std::string("Image decode failed: ") + ex.what()),
                                              cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
                }
            }
        }
    }
    std::vector<size_t> cnt_bps;
    auto ids = encode_chat_cached(st, cnt_msgs, true, cnt_effort, cnt_tools, nullptr,
                                  /*system_before_tools=*/true, &cnt_bps, cnt_tool_bps);
    Json::Object resp;
    resp["input_tokens"] = static_cast<int64_t>(ids.size());
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
}

// One generation request: /v1/chat/completions, /v1/completions or /v1/messages.
// parse() runs before infer_mtx is taken, run_locked() holds it for prefill and decode, and send_response()
// serializes and sends the result after it is released. Each returns false when the request ends there.
struct GenerationRequest {
    ServerState& st;
    int& fd;
    const ApiMode api_mode;
    const bool is_chat;
    const bool is_anthropic;
    const bool client_keep_alive;
    const bool resp_keep_alive;
    const std::string& cors;

    GenerationRequest(ServerState& st_, int& fd_, ApiMode api_mode_, bool client_keep_alive_,
                      bool resp_keep_alive_, const std::string& cors_)
        : st(st_), fd(fd_), api_mode(api_mode_), is_chat(api_mode_ != ApiMode::OPENAI_COMPLETION),
          is_anthropic(api_mode_ == ApiMode::ANTHROPIC_MESSAGES), client_keep_alive(client_keep_alive_),
          resp_keep_alive(resp_keep_alive_), cors(cors_) {}

    bool parse(std::string& body);
    bool run_locked();
    bool send_response();

    void send_api_error(int status, const char* status_text, const char* anth_type, const std::string& msg,
                        const char* oai_code = nullptr) {
        const bool ka = resp_keep_alive && status >= 400 && status < 500;
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, ka, oai_code);
    }

    // Request options and prompt, set by parse().
    std::string resp_model_id;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 0;
    SamplerConfig sc;
    std::vector<std::string> stop_seqs;
    std::string effort = "none";
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    bool system_before_tools = false;
    bool suppress_tools = false;
    ToolSchemaMap tool_schemas;
    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<int> completion_prompt_ids;
    bool thinking_enabled = false;
    bool allow_tool_parsing = false;
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    // A non-streaming keep-alive client that closes its side has gone away.
    bool detect_fin = false;

    // Anthropic content blocks in output order, so a non-streaming response keeps thinking, text and tool_use order.
    struct AnthOutBlock {
        enum class Kind { THINKING, TEXT, TOOL_USE } kind;
        std::string text;
        ToolCall tool;
    };

    // Outputs filled in under infer_mtx; serialized and sent after infer_mtx is released.
    bool has_deferred_error = false;
    int deferred_err_status = 500;
    const char* deferred_err_status_text = "Internal Server Error";
    const char* deferred_err_anth_type = "api_error";
    const char* deferred_err_oai_code = nullptr;
    std::string deferred_err_msg;
    bool headers_sent = false;
    bool conn_ok = true;
    bool completed_ok = false;
    bool want_disk_save = false;
    // The writer thread is joined after infer_mtx is released (run_locked has returned) and before the
    // connection guard in handle_connection closes fd.
    AsyncSseWriter sse_writer;

    size_t prompt_len_out = 0;
    int start_idx_out = 0;
    int max_cache_created_pos_out = 0;
    int gen_count_out = 0;
    std::string req_id_out;
    int64_t created_out = 0;
    std::string finish_reason_out = "length";
    bool hit_stop_out = false;
    std::string matched_stop_seq_out;
    std::string full_reasoning_out;
    std::string full_content_out;
    std::vector<ToolCall> emitted_tools_out;
    std::vector<AnthOutBlock> anth_blocks_out;
    std::string deferred_final_sse;

    // Anthropic SSE block state, shared by decode and the final framing done after the lock is released
    enum class AnthBlock { NONE, THINKING, TEXT };
    AnthBlock anth_open_out = AnthBlock::NONE;
    int anth_block_idx_out = 0;
};

// Parses and validates the request and tokenizes the prompt when no image needs encoding. Runs outside infer_mtx,
// so a malformed request gets its 400 without waiting.
bool GenerationRequest::parse(std::string& body) {
    // Parse and validate the request JSON outside infer_mtx, so a malformed request gets its 400 without waiting.
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_api_error(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return false;
    }
    // Free the raw request body once it is parsed: it can be up to 64 MiB and inference does not need it.
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_api_error(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return false;
    }

    resp_model_id = (is_anthropic && req.contains("model") && req["model"].is_string() && !req["model"].as_string().empty())
        ? req["model"].as_string() : st.model_id;
    stream = req["stream"].as_bool(false);
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        include_usage = req["stream_options"]["include_usage"].as_bool(false);
    }

    int64_t raw_max_tokens = 131072;
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        raw_max_tokens = req["max_tokens"].as_int(131072);
    } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        raw_max_tokens = req["max_completion_tokens"].as_int(131072);
    }
    if (raw_max_tokens < 0) {
        send_api_error(400, "Bad Request", "invalid_request_error", "max_tokens must be >= 0");
        return false;
    }
    max_tokens = static_cast<int>(std::min<int64_t>(raw_max_tokens, std::numeric_limits<int>::max()));

    const double raw_temp = req["temperature"].as_double(1.0);
    const int64_t raw_top_k = req["top_k"].as_int(20);
    const double raw_top_p = req["top_p"].as_double(0.95);
    const double raw_pres = req["presence_penalty"].as_double(0.4);
    const double raw_rep  = req["repetition_penalty"].as_double(1.0);
    sc.temperature      = static_cast<float>(std::clamp(raw_temp, 0.0, 100.0));
    sc.top_k            = static_cast<int>(std::clamp<int64_t>(raw_top_k, 0, std::numeric_limits<int>::max()));
    sc.top_p            = static_cast<float>(std::clamp(raw_top_p, 0.0, 1.0));
    sc.presence_penalty = static_cast<float>(std::clamp(raw_pres, -100.0, 100.0));
    sc.repeat_penalty   = static_cast<float>(std::clamp(raw_rep, 0.01, 100.0));
    if (req.contains("seed") && req["seed"].is_number()) {
        sc.seed = static_cast<uint64_t>(req["seed"].as_int());
    } else {
        sc.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    // Stop sequences (`stop_sequences` for Anthropic, `stop` for OpenAI); at most 32 are kept.
    const char* stop_key = is_anthropic ? "stop_sequences" : "stop";
    if (req.contains(stop_key) && !req[stop_key].is_null()) {
        const Json& sv_root = req[stop_key];
        if (!is_anthropic && sv_root.is_string()) {
            const auto& s = sv_root.as_string();
            if (!s.empty()) stop_seqs.push_back(s);
        } else if (sv_root.is_array()) {
            for (const auto& sv : sv_root.as_array()) {
                if (!sv.is_string()) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " array elements must be strings");
                    return false;
                }
                if (!sv.as_string().empty() && stop_seqs.size() < 32) {
                    stop_seqs.push_back(sv.as_string());
                }
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           is_anthropic ? "stop_sequences must be an array of strings"
                                        : "stop must be a string or array of strings");
            return false;
        }
    }

    system_before_tools = is_anthropic;
    tool_schemas = extract_tool_schemas(req);


    if (is_anthropic) {
        std::string parse_err;
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_chat) {
        std::string parse_err;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/false, st.cfg.default_effort)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else {
        if (!req.contains("prompt")) {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt is required");
            return false;
        }
        const Json& jp = req["prompt"];
        if (jp.is_string()) {
            completion_prompt_ids = st.tok.encode(jp.as_string(), true);
        } else if (jp.is_array() && !jp.as_array().empty()) {
            const auto& arr = jp.as_array();
            if (arr[0].is_string()) {
                std::string joined;
                for (const auto& el : arr) {
                    if (!el.is_string()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    joined += el.as_string();
                }
                completion_prompt_ids = st.tok.encode(joined, true);
            } else if (arr[0].is_int()) {
                const int V = st.model.info().vocab_size;
                completion_prompt_ids.reserve(arr.size());
                for (const auto& el : arr) {
                    if (!el.is_int()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    int64_t tid = el.as_int();
                    if (tid < 0 || tid >= V) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                        return false;
                    }
                    completion_prompt_ids.push_back(static_cast<int>(tid));
                }
            } else {
                send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a string or array");
                return false;
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or array");
            return false;
        }
        if (completion_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
    }
    effort = normalize_effort_string(effort);
    thinking_enabled = (effort != "none");
    allow_tool_parsing = is_chat && !tools_json.empty() && !suppress_tools;

    // Resolve cached image metadata outside infer_mtx. An image seen before keeps its hash and token count
    // and is not encoded again when its tokens are inside a reused prefix.
    if (is_chat && !pending_images.empty()) {
        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
    }

    // Tokenize outside infer_mtx when no image needs encoding. Tokenization then overlaps another request's
    // GPU work, and an empty or overlong prompt is rejected without waiting for the lock.
    pre_tokenized = (!is_chat || pending_images.empty() || img_state.all_meta_known);
    if (pre_tokenized) {
        if (is_chat) {
            pre_prompt_ids = encode_chat_cached(
                st, msgs, true, effort, tools_json, &pre_sys_prefix_len,
                system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        } else {
            pre_prompt_ids = std::move(completion_prompt_ids);
        }
        if (pre_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                           ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")",
                           "context_length_exceeded");
            return false;
        }
    }

    detect_fin = (!stream && client_keep_alive);
    return true;
}

// Prefill and decode under infer_mtx. Streams tokens as they are produced and leaves the final frames and the
// non-streaming response in the *_out members.
bool GenerationRequest::run_locked() {
    // Count this request as waiting before taking infer_mtx, so a running /prewarm stops and releases the lock.
    struct UrgentWaitGuard {
        std::atomic<int>& counter;
        bool active = true;
        explicit UrgentWaitGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (active) {
                counter.fetch_sub(1, std::memory_order_acq_rel);
                active = false;
            }
        }
        ~UrgentWaitGuard() { release(); }
    } urgent_guard(st.urgent_requests);

    // infer_mtx serializes all model, vision and state access across connections.
    std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
    urgent_guard.release();
    struct ReqEndGuard {
        ServerState& st;
        ~ReqEndGuard() {
            st.model.set_prefill_cancel_check({});
            st.model.set_max_spec_tokens(0);
            st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                     std::memory_order_relaxed);
        }
    } req_end_guard{st};
    if (is_client_disconnected(fd, detect_fin)) {
        return false;
    }
    if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = "Server shutting down";
        return true;
    }
    bool model_dirty = false;

    try {
        double vis_ms = 0.0;
        // Image encoding stops between images when the client goes away or the server shuts down.
        const auto images_cancelled = [&]() {
            return g_shutdown_requested.load(std::memory_order_relaxed) || is_client_disconnected(fd, detect_fin);
        };
        const auto defer_image_error = [&](std::string msg, bool cancelled) {
            has_deferred_error = true;
            deferred_err_status = cancelled ? 503 : 400;
            deferred_err_status_text = cancelled ? "Service Unavailable" : "Bad Request";
            deferred_err_anth_type = cancelled ? "api_error" : "invalid_request_error";
            deferred_err_msg = cancelled ? std::string("request cancelled") : std::move(msg);
        };
        {
            std::string img_err;
            bool cancelled = false;
            if (!encode_missing_image_meta(st, pending_images, msgs, img_state, vis_ms, img_err,
                                           images_cancelled, &cancelled)) {
                defer_image_error(std::move(img_err), cancelled);
            }
        }

        if (!has_deferred_error) {
            const size_t total_req_images = pending_images.size();
            size_t sys_prefix_len = pre_sys_prefix_len;
            std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
            std::vector<int> prompt_ids;
            if (pre_tokenized) {
                prompt_ids = std::move(pre_prompt_ids);
            } else {
                prompt_ids = encode_chat_cached(
                    st, msgs, true, effort, tools_json, &sys_prefix_len,
                    system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                if (prompt_ids.empty()) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "empty prompt";
                } else if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_oai_code = "context_length_exceeded";
                    deferred_err_msg = "Prompt length (" + std::to_string(prompt_ids.size()) +
                                       ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")";
                }
            }

            if (!has_deferred_error) {
                const auto& req_image_hashes = img_state.hashes;
                PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                              /*allow_exact_match=*/false, model_dirty);
                const int start_idx = pr.start_idx;
                const size_t reused_images = pr.reused_images;
                const double restore_ms = pr.restore_ms;
                const char* restore_src = pr.src;

                // Only the images at index >= reused_images need an EncodedImage.
                std::vector<EncodedImage> new_images;
                {
                    std::string img_err;
                    bool cancelled = false;
                    if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                     new_images, vis_ms, img_err, images_cancelled, &cancelled)) {
                        model_dirty = false;
                        defer_image_error(std::move(img_err), cancelled);
                    }
                }

                if (!has_deferred_error) {
                    Sampler sampler(sc);
                    for (int id : prompt_ids) sampler.observe(id);

                    auto t_req = std::chrono::steady_clock::now();
                    StepStats pf_stats{};
                    int argmax_tok = 0;
                    const float* logits = nullptr;

                    // Snapshot cut points inside the prefill:
                    // (a) the leading system+tools prefix (pin_priority=2, also saved to disk when long enough)
                    // (b) explicit cache_control breakpoints:
                    //     - interior cross-turn breakpoints (before any volatile tail): pin_priority=2,
                    //       async disk save with flat min_advance_tokens (never suppressed by tokens/8).
                    //     - prompt-tail breakpoints (within 64 tokens of prompt_ids.size(), after the
                    //       volatile tail) when an interior breakpoint already exists: pin_priority=1,
                    //       RAM-only so they help in-turn tool continuations without evicting reusable
                    //       cross-turn breakpoints from RAM or the disk cache.
                    struct PrefillCut {
                        int pos = 0;
                        bool save_disk = false;
                        int pin_priority = 2;
                        bool explicit_cache_control = false;
                        bool scale_disk_advance = true;
                    };
                    size_t max_interior_explicit_bp = 0u;
                    for (size_t bp : cache_breakpoints) {
                        if (bp >= 16u && bp < prompt_ids.size() &&
                            !mi::state_bank::is_prompt_tail_breakpoint(bp, prompt_ids.size())) {
                            max_interior_explicit_bp = std::max(max_interior_explicit_bp, bp);
                        }
                    }
                    const bool has_interior_explicit_bp = (max_interior_explicit_bp > 0u);
                    const bool has_recent_interior_bp = has_interior_explicit_bp &&
                        ((prompt_ids.size() - max_interior_explicit_bp) <= 8192u);

                    std::vector<PrefillCut> cuts;
                    if (is_chat && sys_prefix_len >= 128 && sys_prefix_len < prompt_ids.size() &&
                        static_cast<int>(sys_prefix_len) > start_idx) {
                        bool save_sys_disk = st.disk_cache.enabled() &&
                                             static_cast<int>(sys_prefix_len) >= st.cfg.min_disk_cache_tokens;
                        cuts.push_back(PrefillCut{static_cast<int>(sys_prefix_len), save_sys_disk, 2, false, true});
                    }
                    for (size_t bp : cache_breakpoints) {
                        if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                            const bool is_tail_bp = has_interior_explicit_bp &&
                                mi::state_bank::is_prompt_tail_breakpoint(bp, prompt_ids.size());
                            const bool save_bp_disk = !is_tail_bp && st.disk_cache.enabled() &&
                                                      static_cast<int>(bp) >= st.cfg.min_disk_cache_tokens;
                            const int pin_prio = is_tail_bp ? 1 : 2;
                            const bool scale_adv = is_tail_bp;
                            cuts.push_back(PrefillCut{static_cast<int>(bp), save_bp_disk, pin_prio, true, scale_adv});
                        }
                    }
                    std::sort(cuts.begin(), cuts.end(), [](const PrefillCut& a, const PrefillCut& b) { return a.pos < b.pos; });
                    std::vector<PrefillCut> merged_cuts;
                    for (const auto& c : cuts) {
                        if (!merged_cuts.empty() && c.pos == merged_cuts.back().pos) {
                            merged_cuts.back().save_disk = merged_cuts.back().save_disk || c.save_disk;
                            merged_cuts.back().pin_priority = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                            merged_cuts.back().explicit_cache_control =
                                merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            merged_cuts.back().scale_disk_advance =
                                merged_cuts.back().scale_disk_advance && c.scale_disk_advance;
                        } else if (!merged_cuts.empty() && (c.pos - merged_cuts.back().pos) < 64) {
                            const bool merge_cc = merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            const int merge_prio = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                            const bool merge_scale = merged_cuts.back().scale_disk_advance && c.scale_disk_advance;
                            if (c.save_disk && !merged_cuts.back().save_disk) merged_cuts.back() = c;
                            merged_cuts.back().explicit_cache_control = merge_cc;
                            merged_cuts.back().pin_priority = merge_prio;
                            merged_cuts.back().scale_disk_advance = merge_scale;
                        } else {
                            merged_cuts.push_back(c);
                        }
                    }
                    if (merged_cuts.size() > 4) {
                        // Keep the first cut and the last 3, which bounds the RAM snapshot slots one request takes.
                        std::vector<PrefillCut> trimmed;
                        trimmed.push_back(merged_cuts.front());
                        for (size_t k = merged_cuts.size() - 3; k < merged_cuts.size(); ++k) {
                            trimmed.push_back(merged_cuts[k]);
                        }
                        merged_cuts = std::move(trimmed);
                    }

                    const int img_tok = st.model.image_token_id();

                    auto salvage_prefill_prefix = [&](int done_pos) {
                        done_pos = std::clamp(done_pos, 0, static_cast<int>(prompt_ids.size()));
                        int salvaged_toks = 0;
                        // A cut inside an image span cannot be kept as state; the live state is reset instead.
                        if (is_mid_image_cut(prompt_ids, img_tok, done_pos)) {
                            st.model.reset();
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                            st.cached_position.store(0, std::memory_order_relaxed);
                        } else {
                            const size_t done_imgs = std::min(req_image_hashes.size(),
                                                              reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, done_pos));
                            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_pos);
                            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + done_imgs);
                            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                            if (done_pos >= 32 && done_pos == st.model.position()) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            salvaged_toks = done_pos;
                        }
                        model_dirty = false;
                        std::fprintf(stderr, "[req] prefill cancelled salvaged=%d tok (prompt=%zu, cached=%d[%s], api=%s)\n",
                                     salvaged_toks, prompt_ids.size(), start_idx, restore_src,
                                     is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    };

                    // Send the SSE headers before prefill starts; validation, tokenization and image encoding
                    // have already succeeded. The `: keep-alive` comments sent during a long prefill then fail
                    // with RST or EPIPE once the client has closed, while a client that only half-closed with
                    // SHUT_WR keeps its stream.
                    auto last_sse_send = SteadyClock::now();
                    bool prefill_aborted = false;
                    if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
                        conn_ok = false;
                        salvage_prefill_prefix(start_idx);
                        prefill_aborted = true;
                    } else if (stream && !headers_sent) {
                        std::string sse_hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n";
                        sse_hdr += cors_header_lines(cors);
                        sse_hdr += "Connection: close\r\n\r\n";
                        sse_writer.start(fd);
                        if (!sse_writer.enqueue(std::move(sse_hdr))) {
                            conn_ok = false;
                            salvage_prefill_prefix(start_idx);
                            prefill_aborted = true;
                        } else {
                            headers_sent = true;
                            last_sse_send = SteadyClock::now();
                        }
                    }

                    // The model polls this during prefill. It stops on shutdown or a lost client, and for a
                    // stream it sends a `: keep-alive` comment every 200 ms.
                    auto check_prefill_cancel = [&]() -> bool {
                        if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
                        if (is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                            return true;
                        }
                        if (stream && headers_sent) {
                            if (!sse_writer.ok()) {
                                conn_ok = false;
                                return true;
                            }
                            auto now = SteadyClock::now();
                            if (now - last_sse_send >= std::chrono::milliseconds(200)) {
                                if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                    conn_ok = false;
                                    return true;
                                }
                                last_sse_send = now;
                            }
                        }
                        return false;
                    };
                    st.model.set_prefill_cancel_check(check_prefill_cancel);

                    int cur_pos = start_idx;
                    int max_cache_created_pos = start_idx;
                    size_t img_cursor = 0;
                    if (!prefill_aborted) {
                        const size_t new_pf_toks = prompt_ids.size() - static_cast<size_t>(start_idx);
                        std::fprintf(stderr, "[req] prefill prompt=%zu (cached=%d[%s], new=%zu, tools=%zu, stream=%d, api=%s)...\n",
                                     prompt_ids.size(), start_idx, restore_src, new_pf_toks, tools_json.size(),
                                     stream ? 1 : 0, is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    }
                    for (const auto& cut : merged_cuts) {
                        if (prefill_aborted) break;
                        if (check_prefill_cancel()) {
                            salvage_prefill_prefix(cur_pos);
                            prefill_aborted = true;
                            break;
                        }
                        StepStats seg_stats{};
                        const size_t seg_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, cut.pos);
                        run_prefill_segment(st.model, prompt_ids.data() + cur_pos, cut.pos - cur_pos,
                                            new_images, img_cursor, seg_imgs, nullptr, &seg_stats);
                        pf_stats.gpu_ms += seg_stats.gpu_ms;
                        if (st.model.was_prefill_cancelled()) {
                            salvage_prefill_prefix(st.model.position());
                            prefill_aborted = true;
                            break;
                        }
                        img_cursor += seg_imgs;
                        cur_pos = cut.pos;

                        std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                        const size_t n_hashes = std::min(req_image_hashes.size(), reused_images + img_cursor);
                        std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                        bool cut_ram_saved = st.model.save_ram_snapshot(seg_toks, seg_hashes, cut.pin_priority);
                        bool cut_disk_saved = false;
                        if (cut.save_disk) {
                            cut_disk_saved = st.disk_cache.save(st.model, seg_toks, seg_hashes,
                                                                /*min_advance_tokens=*/512, /*skip_if_busy=*/true,
                                                                /*scale_advance_with_len=*/cut.scale_disk_advance);
                        }
                        if (cut.explicit_cache_control && (cut_ram_saved || cut_disk_saved)) {
                            max_cache_created_pos = std::max(max_cache_created_pos, cur_pos);
                        }
                    }

                    if (!prefill_aborted && check_prefill_cancel()) {
                        salvage_prefill_prefix(cur_pos);
                        prefill_aborted = true;
                    }

                    bool saved_n_minus_1 = false;
                    if (!prefill_aborted) {
                        const int tail_len = static_cast<int>(prompt_ids.size()) - cur_pos;
                        const bool last_tok_is_img = (img_tok >= 0 && !prompt_ids.empty() && prompt_ids.back() == img_tok);
                        const size_t rem_imgs = (img_cursor < new_images.size()) ? (new_images.size() - img_cursor) : 0;
                        if (mi::state_bank::should_split_n_minus_1_snapshot(tail_len, prompt_ids.size(), last_tok_is_img)) {
                            // Split a long tail into [cur_pos, N-1) and the final token, and snapshot the state
                            // at N-1. restore_best_ram_snapshot() and disk_cache.try_restore() need a state
                            // shorter than the prompt, so a replay of the same prompt restores N-1 tokens and
                            // prefills one.
                            StepStats tail_stats{};
                            run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len - 1,
                                new_images,
                                img_cursor, rem_imgs,
                                nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled() || check_prefill_cancel()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            } else {
                                if (static_cast<int>(prompt_ids.size() - 1) == st.model.position()) {
                                    std::vector<int> pre_toks(prompt_ids.begin(), prompt_ids.end() - 1);
                                    (void)st.model.save_ram_snapshot(pre_toks, req_image_hashes, /*pin_priority=*/1);
                                    if (!has_recent_interior_bp && st.disk_cache.enabled() && tail_len >= st.cfg.min_disk_cache_tokens) {
                                        (void)st.disk_cache.save(st.model, pre_toks, req_image_hashes,
                                                                 /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                    }
                                    saved_n_minus_1 = true;
                                }
                                StepStats last_stats{};
                                logits = run_prefill_segment(
                                    st.model,
                                    &prompt_ids.back(),
                                    1,
                                    new_images,
                                    new_images.size(), 0,
                                    sampler.is_greedy() ? &argmax_tok : nullptr,
                                    &last_stats
                                );
                                pf_stats.gpu_ms += last_stats.gpu_ms;
                                if (st.model.was_prefill_cancelled()) {
                                    salvage_prefill_prefix(st.model.position());
                                    prefill_aborted = true;
                                }
                            }
                        } else {
                            StepStats tail_stats{};
                            logits = run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len,
                                new_images,
                                img_cursor, rem_imgs,
                                sampler.is_greedy() ? &argmax_tok : nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            }
                        }
                    }

                    if (!prefill_aborted) {
                        st.model.set_prefill_cancel_check({});
                        st.state_tokens = prompt_ids;
                        st.state_image_hashes = req_image_hashes;
                        st.cached_position.store(st.model.position(), std::memory_order_relaxed);

                        // (c) RAM snapshot after prefill and before generation (pin_priority=1): a follow-up whose
                        // assistant turn tokenizes differently from what was generated can roll back to here.
                        // Skipped when the N-1 snapshot was saved above, to save a slot.
                        if (!saved_n_minus_1 && st.state_tokens.size() >= 32 &&
                            static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                        }

                        // Clamp max_tokens to the context left, so decode cannot run past max_seq_len.
                        const int remaining_ctx = std::max(0, st.model.info().max_seq_len - st.model.position());
                        const int eff_max_tokens = std::min(max_tokens, remaining_ctx);

                        int next_tok = 0;
                        if (eff_max_tokens > 0) {
                            next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, st.model.info().vocab_size);
                        }
                        auto t_first = std::chrono::steady_clock::now();
                        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_req).count() + restore_ms + vis_ms;

                        const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                        std::string req_id = (is_anthropic ? "msg_" : "chatcmpl-") +
                                             std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
                        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();

                        conn_ok = true;
                        if (stream && !headers_sent) {
                            std::string sse_hdr =
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\n";
                            sse_hdr += cors_header_lines(cors);
                            sse_hdr += "Connection: close\r\n\r\n";
                            sse_writer.start(fd);
                            if (!sse_writer.enqueue(std::move(sse_hdr))) {
                                conn_ok = false;
                            } else {
                                headers_sent = true;
                                last_sse_send = SteadyClock::now();
                            }
                        }

                        // Unified output state machine: reasoning, content, tool calls, UTF-8 holdback, and stop sequences.
                        const bool is_inkling = (st.model.info().arch == "inkling2");
                        mi::text::OutputFsmConfig fsm_cfg{};
                        fsm_cfg.start_in_reasoning = is_chat && thinking_enabled;
                        fsm_cfg.parse_think_tags = is_chat && !is_inkling;
                        fsm_cfg.parse_think_open = false; // Chat template opens <think>; literal <think> in content stays text.
                        fsm_cfg.parse_tool_calls = is_chat && !is_inkling && allow_tool_parsing;
                        fsm_cfg.strip_post_think_newlines = is_chat && !is_inkling;
                        fsm_cfg.validate_utf8 = true;
                        fsm_cfg.stop_sequences = stop_seqs;
                        mi::text::OutputFsm fsm(std::move(fsm_cfg));
                        std::vector<mi::text::OutputEvent> fsm_events;
                        fsm_events.reserve(8);
                        std::string tool_buf;
                        std::string full_reasoning;
                        std::string full_content;
                        std::vector<ToolCall> emitted_tools;
                        std::vector<AnthOutBlock> anth_blocks;
                        bool hit_stop = false;
                        std::string matched_stop_seq;
                        std::string finish_reason = "length";

                        // Anthropic SSE state: the open block and the next content_block index
                        AnthBlock anth_open = AnthBlock::NONE;
                        int anth_block_idx = 0;

                        // SSE output buffer. With defer_sse_flush set, the frames of one speculative batch are sent
                        // together. Text and thinking deltas are formatted into it without a Json::Object.
                        std::string sse_buf;
                        if (stream) sse_buf.reserve(4096);
                        bool defer_sse_flush = false;

                        std::string oai_prefix;
                        std::string oai_suffix;
                        if (stream && !is_anthropic) {
                            oai_prefix.reserve(64);
                            oai_prefix += "data: {\"choices\":[{\"";
                            oai_prefix += is_chat ? "delta\":" : "text\":";
                            oai_suffix.reserve(192);
                            oai_suffix += ",\"finish_reason\":null,\"index\":0}],\"created\":";
                            oai_suffix += std::to_string(created);
                            oai_suffix += ",\"id\":";
                            Json::escape_string_into(oai_suffix, req_id);
                            oai_suffix += ",\"model\":";
                            Json::escape_string_into(oai_suffix, st.model_id);
                            oai_suffix += ",\"object\":\"";
                            oai_suffix += is_chat ? "chat.completion.chunk" : "text_completion";
                            oai_suffix += "\"}\n\n";
                        }

                        auto flush_sse = [&]() -> bool {
                            if (!stream || sse_buf.empty()) return conn_ok;
                            if (!conn_ok) {
                                sse_buf.clear();
                                return false;
                            }
                            // Hand the frames to AsyncSseWriter; send() is not called while infer_mtx is held.
                            std::string payload;
                            payload.swap(sse_buf);
                            sse_buf.reserve(4096);
                            if (!sse_writer.enqueue(std::move(payload))) {
                                conn_ok = false;
                                return false;
                            }
                            last_sse_send = SteadyClock::now();
                            return true;
                        };

                        auto send_anth_event = [&](const char* event_name, Json::Object payload) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            sse_buf += "event: ";
                            sse_buf += event_name;
                            sse_buf += "\ndata: ";
                            Json(std::move(payload)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        auto close_anth_block = [&]() {
                            if (!is_anthropic || !stream || !conn_ok || anth_open == AnthBlock::NONE) return;
                            if (anth_open == AnthBlock::THINKING) {
                                Json::Object sd;
                                sd["type"] = "signature_delta";
                                sd["signature"] = "mometal";
                                Json::Object ev;
                                ev["type"] = "content_block_delta";
                                ev["index"] = anth_block_idx;
                                ev["delta"] = std::move(sd);
                                send_anth_event("content_block_delta", std::move(ev));
                            }
                            Json::Object stop_ev;
                            stop_ev["type"] = "content_block_stop";
                            stop_ev["index"] = anth_block_idx;
                            send_anth_event("content_block_stop", std::move(stop_ev));
                            ++anth_block_idx;
                            anth_open = AnthBlock::NONE;
                        };

                        auto send_sse_delta = [&](Json::Object delta) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            Json::Object ch;
                            ch["index"] = 0;
                            if (is_chat) ch["delta"] = std::move(delta);
                            else ch["text"] = delta.count("content") ? delta["content"].as_string() : "";
                            ch["finish_reason"] = nullptr;
                            Json::Array choices;
                            choices.push_back(Json(std::move(ch)));
                            Json::Object chunk;
                            chunk["id"] = req_id;
                            chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                            chunk["created"] = created;
                            chunk["model"] = st.model_id;
                            chunk["choices"] = std::move(choices);
                            sse_buf += "data: ";
                            Json(std::move(chunk)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        // Anthropic cache accounting: input + cache_creation + cache_read == prompt_ids.size()
                        const int64_t anth_cache_read = static_cast<int64_t>(start_idx);
                        const int64_t anth_cache_create = std::max<int64_t>(
                            0, static_cast<int64_t>(max_cache_created_pos) - static_cast<int64_t>(start_idx));
                        const int64_t anth_uncached_in = std::max<int64_t>(
                            0, static_cast<int64_t>(prompt_ids.size()) - anth_cache_read - anth_cache_create);

                        // Emit initial SSE framing
                        if (stream && conn_ok) {
                            if (is_anthropic) {
                                Json::Object u;
                                u["input_tokens"] = anth_uncached_in;
                                u["cache_creation_input_tokens"] = anth_cache_create;
                                u["cache_read_input_tokens"] = anth_cache_read;
                                u["output_tokens"] = static_cast<int64_t>(0);
                                Json::Object msg;
                                msg["id"] = req_id;
                                msg["type"] = "message";
                                msg["role"] = "assistant";
                                msg["model"] = resp_model_id;
                                msg["content"] = Json::Array{};
                                msg["stop_reason"] = nullptr;
                                msg["stop_sequence"] = nullptr;
                                msg["usage"] = std::move(u);
                                Json::Object start_ev;
                                start_ev["type"] = "message_start";
                                start_ev["message"] = std::move(msg);
                                send_anth_event("message_start", std::move(start_ev));
                            } else if (is_chat) {
                                Json::Object init_d;
                                init_d["role"] = "assistant";
                                send_sse_delta(std::move(init_d));
                            }
                        }

                        auto emit_reasoning_final = [&](const std::string& r) {
                            if (!conn_ok || r.empty()) return;
                            full_reasoning += r;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::THINKING) {
                                        anth_blocks.back().text += r;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::THINKING, r, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::THINKING) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "thinking";
                                    cb["thinking"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::THINKING;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"thinking\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += ",\"type\":\"thinking_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"reasoning_content\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += '}';
                            } else {
                                sse_buf += "\"\"";
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        auto emit_content_final = [&](const std::string& s) {
                            if (!conn_ok || s.empty()) return;
                            full_content += s;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::TEXT) {
                                        anth_blocks.back().text += s;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TEXT, s, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::TEXT) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "text";
                                    cb["text"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::TEXT;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"text\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += ",\"type\":\"text_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"content\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += '}';
                            } else {
                                Json::escape_string_into(sse_buf, s);
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        auto emit_tool_call = [&](const std::string& raw_name, const std::string& raw_args_json) {
                            if (!conn_ok) return;
                            std::string name = sanitize_utf8(raw_name);
                            std::string args_json = sanitize_utf8(raw_args_json);
                            int tc_idx = static_cast<int>(emitted_tools.size());
                            std::string tc_id = (is_anthropic ? "toolu_" : "call_") + std::to_string(st.server_epoch) + "_" +
                                                std::to_string(rseq) + "_" + std::to_string(tc_idx);
                            emitted_tools.push_back(ToolCall{tc_id, name, args_json});
                            if (!stream) {
                                if (is_anthropic) {
                                    anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TOOL_USE, {}, emitted_tools.back()});
                                }
                                return;
                            }
                            if (is_anthropic) {
                                close_anth_block();
                                Json::Object cb;
                                cb["type"] = "tool_use";
                                cb["id"] = tc_id;
                                cb["name"] = name;
                                cb["input"] = Json::Object{};
                                Json::Object start_ev;
                                start_ev["type"] = "content_block_start";
                                start_ev["index"] = anth_block_idx;
                                start_ev["content_block"] = std::move(cb);
                                send_anth_event("content_block_start", std::move(start_ev));

                                if (!args_json.empty()) {
                                    Json::Object d;
                                    d["type"] = "input_json_delta";
                                    d["partial_json"] = args_json;
                                    Json::Object delta_ev;
                                    delta_ev["type"] = "content_block_delta";
                                    delta_ev["index"] = anth_block_idx;
                                    delta_ev["delta"] = std::move(d);
                                    send_anth_event("content_block_delta", std::move(delta_ev));
                                }

                                Json::Object stop_ev;
                                stop_ev["type"] = "content_block_stop";
                                stop_ev["index"] = anth_block_idx;
                                send_anth_event("content_block_stop", std::move(stop_ev));
                                ++anth_block_idx;
                            } else {
                                Json::Object fn;
                                fn["name"] = name;
                                fn["arguments"] = args_json;
                                Json::Object tc;
                                tc["index"] = tc_idx;
                                tc["id"] = tc_id;
                                tc["type"] = "function";
                                tc["function"] = std::move(fn);
                                Json::Array arr;
                                arr.push_back(Json(std::move(tc)));
                                Json::Object d;
                                d["tool_calls"] = std::move(arr);
                                send_sse_delta(std::move(d));
                            }
                        };

                        auto dispatch_literal_events = [&](const std::vector<mi::text::OutputEvent>& evs) {
                            for (const auto& ev : evs) {
                                if (!conn_ok || hit_stop) break;
                                if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA) {
                                    emit_content_final(ev.text);
                                } else if (ev.kind == mi::text::OutputEventKind::STOP_HIT) {
                                    hit_stop = true;
                                    matched_stop_seq = ev.text;
                                    finish_reason = "stop";
                                }
                            }
                        };

                        auto dispatch_fsm_events = [&]() {
                            for (const auto& ev : fsm_events) {
                                if (!conn_ok || hit_stop) break;
                                switch (ev.kind) {
                                    case mi::text::OutputEventKind::REASONING_DELTA:
                                        emit_reasoning_final(ev.text);
                                        break;
                                    case mi::text::OutputEventKind::TEXT_DELTA:
                                        emit_content_final(ev.text);
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_START:
                                        tool_buf.clear();
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_DELTA:
                                        tool_buf += ev.text;
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_END: {
                                        if (!tool_buf.empty()) {
                                            std::string fn_name, args_json;
                                            if (allow_tool_parsing &&
                                                parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                                emit_tool_call(fn_name, args_json);
                                            } else {
                                                std::string raw_fb = is_inkling
                                                    ? tool_buf
                                                    : ("<tool_call>" + tool_buf + "</tool_call>");
                                                std::vector<mi::text::OutputEvent> fb_evs;
                                                fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/false);
                                                dispatch_literal_events(fb_evs);
                                            }
                                            tool_buf.clear();
                                        }
                                        break;
                                    }
                                    case mi::text::OutputEventKind::STOP_HIT:
                                        hit_stop = true;
                                        matched_stop_seq = ev.text;
                                        finish_reason = "stop";
                                        break;
                                }
                            }
                            fsm_events.clear();
                        };

                        int gen_count = 0;
                        int mtp_acc = 0, mtp_dft = 0, pld_hits = 0;
                        auto t_dec0 = std::chrono::steady_clock::now();

                        // Guard against runaway <think> hesitation spirals (e.g. repeating the same 16-token
                        // hesitation phrase >=4x within the recent 1024-token reasoning window): cleanly
                        // inject </think>\n\n so the model immediately produces its answer or tool call.
                        const bool env_disable_think_guard =
                            (std::getenv("MOMETAL_NO_THINK_LOOP_BREAK") != nullptr &&
                             std::string(std::getenv("MOMETAL_NO_THINK_LOOP_BREAK")) == "1");
                        std::vector<int> think_close_seq;
                        if (is_chat && thinking_enabled && !is_inkling && !env_disable_think_guard) {
                            std::vector<int> close_ids = st.tok.encode("</think>", /*parse_special=*/true);
                            if (close_ids.size() == 1) {
                                think_close_seq.push_back(close_ids[0]);
                                std::vector<int> nl_ids = st.tok.encode("\n\n", /*parse_special=*/false);
                                for (int tid : nl_ids) think_close_seq.push_back(tid);
                            }
                        }
                        bool think_loop_break_armed = !think_close_seq.empty();
                        bool think_loop_detected = false;
                        std::vector<int> think_toks;
                        if (think_loop_break_armed) think_toks.reserve(1024);

                        auto check_think_tail_loop = [&](const std::vector<int>& toks) -> bool {
                            constexpr size_t kMinToks = 256;
                            constexpr size_t kWin = 1024;
                            constexpr size_t kPatLen = 16;
                            constexpr int kNeedHits = 4;
                            const size_t n = toks.size();
                            if (n < kMinToks) return false;
                            const size_t lo = (n > kWin) ? (n - kWin) : 0;
                            if (n - lo < kPatLen * static_cast<size_t>(kNeedHits)) return false;
                            const int* pat = toks.data() + (n - kPatLen);
                            const int p0 = pat[0];
                            const int p_last = pat[kPatLen - 1];
                            int hits = 0;
                            size_t pos = n - kPatLen;
                            for (;;) {
                                if (toks[pos] == p0 && toks[pos + kPatLen - 1] == p_last &&
                                    std::memcmp(toks.data() + pos, pat, kPatLen * sizeof(int)) == 0) {
                                    if (++hits >= kNeedHits) return true;
                                    if (pos < lo + (kPatLen / 2)) break;
                                    pos -= (kPatLen / 2);
                                } else {
                                    if (pos == lo) break;
                                    --pos;
                                }
                            }
                            return false;
                        };

                        auto emit_tok = [&](int tok_id, bool& was_emitted) -> bool {
                            was_emitted = false;
                            if (is_eos(tok_id, st.model.info().eos_token_ids)) {
                                finish_reason = "stop";
                                return false;
                            }
                            ++gen_count;
                            was_emitted = true;

                            if (is_inkling && is_chat) {
                                std::string raw_sp = st.tok.decode_token(tok_id, false);
                                if (raw_sp == "<|content_model_end_sampling|>") {
                                    --gen_count;
                                    was_emitted = false;
                                    finish_reason = "stop";
                                    return false;
                                }
                                if (raw_sp == "<|content_thinking|>") {
                                    fsm.enter_reasoning(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_text|>") {
                                    fsm.enter_text(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_invoke_tool_json|>") {
                                    if (allow_tool_parsing) fsm.enter_tool_call(fsm_events);
                                    else fsm.enter_text(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|end_message|>") {
                                    if (fsm.state() == mi::text::OutputFsm::State::TOOL_CALL) {
                                        fsm.finish_tool_call(fsm_events);
                                    } else {
                                        fsm.enter_text(fsm_events);
                                    }
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (st.tok.is_special(tok_id)) return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                std::string piece = st.tok.decode_token(tok_id, true);
                                fsm.feed(piece, fsm_events);
                                dispatch_fsm_events();
                                return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                            }

                            // Chat keeps added tokens (</think>, <tool_call>, ...): OutputFsm parses them incrementally.
                            std::string piece = st.tok.decode_token(tok_id, !is_chat);
                            if (!piece.empty()) {
                                if (is_chat && (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>")) {
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                fsm.feed(piece, fsm_events);
                                dispatch_fsm_events();
                            }
                            if (think_loop_break_armed) {
                                if (fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                    think_toks.push_back(tok_id);
                                    if (!think_loop_detected && check_think_tail_loop(think_toks)) {
                                        think_loop_detected = true;
                                    }
                                } else {
                                    think_loop_break_armed = false;
                                    think_loop_detected = false;
                                    think_toks.clear();
                                }
                            }
                            return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                        };

                        bool first_emitted = false;
                        if (conn_ok && is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                        }
                        bool keep_going = (conn_ok && eff_max_tokens > 0) ? emit_tok(next_tok, first_emitted) : false;
                        std::vector<int> mtp_batch;
                        const int spec_max_batch = std::max(8, st.model.mtp_depth() + 1);
                        bool aborted_by_shutdown = false;
                        while (keep_going) {
                            if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                aborted_by_shutdown = true;
                                break;
                            }
                            if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
                                conn_ok = false;
                                break;
                            }
                            // While output is held back, a keep-alive every second detects a dead client.
                            if (stream && fsm.has_buffered_output()) {
                                auto now = SteadyClock::now();
                                if (now - last_sse_send >= std::chrono::seconds(1)) {
                                    if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                        conn_ok = false;
                                        break;
                                    }
                                    last_sse_send = now;
                                }
                            }
                            if (st.model.position() >= st.model.info().max_seq_len) {
                                finish_reason = "length";
                                break;
                            }
                            if (think_loop_detected && think_loop_break_armed &&
                                fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                const size_t think_n = think_toks.size();
                                think_loop_break_armed = false;
                                think_loop_detected = false;
                                think_toks.clear();
                                const int inject_n = 1 + static_cast<int>(think_close_seq.size());
                                if (st.model.position() + inject_n <= st.model.info().max_seq_len &&
                                    gen_count + static_cast<int>(think_close_seq.size()) < eff_max_tokens) {
                                    std::fprintf(stderr,
                                                 "[req] thinking repetition loop detected at gen=%d (think=%zu); "
                                                 "force-closing </think>\n",
                                                 gen_count, think_n);
                                    std::vector<int> feed;
                                    feed.reserve(static_cast<size_t>(inject_n));
                                    sampler.observe(next_tok);
                                    st.state_tokens.push_back(next_tok);
                                    feed.push_back(next_tok);
                                    for (int ctok : think_close_seq) {
                                        sampler.observe(ctok);
                                        bool emitted_c = false;
                                        keep_going = emit_tok(ctok, emitted_c);
                                        st.state_tokens.push_back(ctok);
                                        feed.push_back(ctok);
                                        if (!keep_going) break;
                                    }
                                    int next_argmax = 0;
                                    const float* lg = st.model.forward(feed.data(), static_cast<int>(feed.size()), &next_argmax);
                                    if (!keep_going) break;
                                    next_tok = sampler.is_greedy()
                                        ? next_argmax
                                        : sampler.sample(lg, st.model.info().vocab_size);
                                    bool emitted_after = false;
                                    keep_going = emit_tok(next_tok, emitted_after);
                                    continue;
                                }
                            }
                            sampler.observe(next_tok);
                            const int rem_toks = eff_max_tokens - gen_count;
                            // Limit a speculative step to the tokens left, so it does not advance model.position()
                            // past max_tokens and leave the model state out of step with state_tokens.
                            const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                            if (allow_spec && sampler.is_greedy() && st.model.has_mtp()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                st.model.forward_mtp_greedy(next_tok, mtp_batch, &ms);
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    int t = mtp_batch[j];
                                    if (j + 1 < mtp_batch.size()) sampler.observe(t);
                                    bool emitted_j = false;
                                    keep_going = emit_tok(t, emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(t);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                            } else if (allow_spec && !sampler.is_greedy() && st.model.supports_mtp_sampled()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                st.model.forward_mtp_sampled(next_tok, sampler, mtp_batch, &ms);
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    bool emitted_j = false;
                                    keep_going = emit_tok(mtp_batch[j], emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(mtp_batch[j]);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                            } else if (sampler.is_greedy()) {
                                st.state_tokens.push_back(next_tok);
                                next_tok = st.model.forward_greedy(next_tok);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            } else {
                                st.state_tokens.push_back(next_tok);
                                const float* lg = st.model.forward(&next_tok, 1);
                                next_tok = sampler.sample(lg, st.model.info().vocab_size);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            }
                        }
                        st.model.set_max_spec_tokens(0);

                        // If a speculative batch advanced model.position() past the emitted tokens (EOS, stop or
                        // max_tokens inside the batch), attempt exact rewind_to() first; clear state_tokens only
                        // if exact recurrent-safe rewind is unavailable.
                        if (static_cast<int>(st.state_tokens.size()) != st.model.position()) {
                            const int target_pos = static_cast<int>(st.state_tokens.size());
                            if (!(st.model.position() > target_pos && st.model.rewind_to(target_pos) &&
                                  st.model.position() == target_pos)) {
                                st.state_tokens.clear();
                                st.state_image_hashes.clear();
                            }
                        }
                        st.cached_position.store(static_cast<int>(st.state_tokens.size()), std::memory_order_relaxed);

                        // The final flush stays in sse_buf; it is sent after infer_mtx is released.
                        defer_sse_flush = stream;
                        if (!hit_stop) {
                            fsm.flush(fsm_events);
                            dispatch_fsm_events();
                            if (!hit_stop && conn_ok &&
                                fsm.state() == mi::text::OutputFsm::State::TOOL_CALL && !tool_buf.empty()) {
                                std::string fn_name, args_json;
                                if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                    emit_tool_call(fn_name, args_json);
                                } else {
                                    std::string raw_fb = is_inkling ? tool_buf : ("<tool_call>" + tool_buf);
                                    std::vector<mi::text::OutputEvent> fb_evs;
                                    fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/true);
                                    dispatch_literal_events(fb_evs);
                                }
                                tool_buf.clear();
                            }
                        }
                        defer_sse_flush = false;

                        if (!emitted_tools.empty() && finish_reason == "stop") {
                            finish_reason = "tool_calls";
                        }

                        auto t_dec1 = std::chrono::steady_clock::now();
                        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                        double dec_tps = (gen_count > 1 && dec_s > 0.0) ? ((gen_count - 1) / dec_s) : 0.0;
                        std::fprintf(stderr, "[req] prompt=%zu (cached=%d[%s], rest=%.1fms, vis=%.1fms, imgs=%zu) gen=%d tools=%zu ttft=%.1fms decode=%.1f tok/s",
                                     prompt_ids.size(), start_idx, restore_src, restore_ms, vis_ms, total_req_images,
                                     gen_count, emitted_tools.size(), ttft_ms, dec_tps);
                        if (mtp_dft > 0) {
                            std::fprintf(stderr, " spec=%d/%d(%.0f%%,pld=%d)", mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft, pld_hits);
                        }
                        std::fprintf(stderr, "\n");

                        // (d) RAM snapshot of the end-of-turn state (pin_priority=1), before infer_mtx is released
                        if (conn_ok && static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            if (st.state_tokens.size() >= 32) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            want_disk_save = st.disk_cache.enabled() &&
                                             static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens;
                        }

                        model_dirty = false;
                        if (aborted_by_shutdown) {
                            // A decode cut short by shutdown returns 503, not a truncated 200.
                            has_deferred_error = true;
                            deferred_err_status = 503;
                            deferred_err_status_text = "Service Unavailable";
                            deferred_err_anth_type = "overloaded_error";
                            deferred_err_msg = "Server shutting down";
                        } else {
                            completed_ok = true;
                            prompt_len_out = prompt_ids.size();
                            start_idx_out = start_idx;
                            max_cache_created_pos_out = max_cache_created_pos;
                            gen_count_out = gen_count;
                            req_id_out = std::move(req_id);
                            created_out = created;
                            finish_reason_out = std::move(finish_reason);
                            hit_stop_out = hit_stop;
                            matched_stop_seq_out = std::move(matched_stop_seq);
                            full_reasoning_out = std::move(full_reasoning);
                            full_content_out = std::move(full_content);
                            emitted_tools_out = std::move(emitted_tools);
                            anth_blocks_out = std::move(anth_blocks);
                            deferred_final_sse = std::move(sse_buf);
                            anth_open_out = anth_open;
                            anth_block_idx_out = anth_block_idx;
                        }
                    } else if (g_shutdown_requested.load(std::memory_order_relaxed) &&
                               !is_client_disconnected(fd, detect_fin)) {
                        has_deferred_error = true;
                        deferred_err_status = 503;
                        deferred_err_status_text = "Service Unavailable";
                        deferred_err_anth_type = "overloaded_error";
                        deferred_err_msg = "Server shutting down";
                    }
                }
            }
        }
    } catch (...) {
        if (model_dirty) reset_model_state(st);
        has_deferred_error = true;
        deferred_err_status = 500;
        deferred_err_status_text = "Internal Server Error";
        deferred_err_anth_type = "api_error";
        deferred_err_msg = current_exception_message();
    }
    return true;
}

// Sends the deferred error or the final response. Runs after infer_mtx is released.
bool GenerationRequest::send_response() {
    // Flush and join AsyncSseWriter outside infer_mtx, before final frames or errors are written to fd directly.
    if (stream && headers_sent) {
        if (!deferred_final_sse.empty() && sse_writer.ok()) {
            sse_writer.enqueue(std::move(deferred_final_sse));
        }
        deferred_final_sse.clear();
        sse_writer.finish();
        if (!sse_writer.ok()) conn_ok = false;
    } else {
        sse_writer.finish();
    }

    if (has_deferred_error) {
        if (headers_sent) {
            if (is_anthropic) {
                Json::Object err_obj;
                err_obj["type"] = deferred_err_anth_type;
                err_obj["message"] = deferred_err_msg;
                Json::Object evt;
                evt["type"] = "error";
                evt["error"] = std::move(err_obj);
                send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else {
                Json::Object err_obj;
                err_obj["message"] = deferred_err_msg;
                err_obj["type"] = "server_error";
                Json::Object evt;
                evt["error"] = std::move(err_obj);
                send_str(fd, "data: " + Json(std::move(evt)).dump() + "\n\n");
                send_str(fd, "data: [DONE]\n\n");
            }
        } else {
            send_api_error(deferred_err_status, deferred_err_status_text, deferred_err_anth_type,
                           deferred_err_msg, deferred_err_oai_code);
        }
        return false;
    }

    if (!completed_ok) {
        return false;
    }

    // The final response is serialized and sent outside infer_mtx.
    const int64_t anth_cache_read = static_cast<int64_t>(start_idx_out);
    const int64_t anth_cache_create = std::max<int64_t>(
        0, static_cast<int64_t>(max_cache_created_pos_out) - static_cast<int64_t>(start_idx_out));
    const int64_t anth_uncached_in = std::max<int64_t>(
        0, static_cast<int64_t>(prompt_len_out) - anth_cache_read - anth_cache_create);

    if (is_anthropic) {
        std::string anth_stop_reason = "end_turn";
        if (!emitted_tools_out.empty() && finish_reason_out != "length") {
            anth_stop_reason = "tool_use";
        } else if (hit_stop_out) {
            anth_stop_reason = "stop_sequence";
        } else if (finish_reason_out == "length") {
            anth_stop_reason = "max_tokens";
        }

        if (stream) {
            if (conn_ok) {
                if (anth_open_out != AnthBlock::NONE) {
                    if (anth_open_out == AnthBlock::THINKING) {
                        Json::Object sd;
                        sd["type"] = "signature_delta";
                        sd["signature"] = "mometal";
                        Json::Object ev;
                        ev["type"] = "content_block_delta";
                        ev["index"] = anth_block_idx_out;
                        ev["delta"] = std::move(sd);
                        deferred_final_sse += "event: content_block_delta\ndata: ";
                        Json(std::move(ev)).dump_into(deferred_final_sse);
                        deferred_final_sse += "\n\n";
                    }
                    Json::Object stop_ev;
                    stop_ev["type"] = "content_block_stop";
                    stop_ev["index"] = anth_block_idx_out;
                    deferred_final_sse += "event: content_block_stop\ndata: ";
                    Json(std::move(stop_ev)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                    ++anth_block_idx_out;
                    anth_open_out = AnthBlock::NONE;
                }
                Json::Object d;
                d["stop_reason"] = anth_stop_reason;
                if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                    d["stop_sequence"] = matched_stop_seq_out;
                } else {
                    d["stop_sequence"] = nullptr;
                }
                Json::Object u;
                u["output_tokens"] = static_cast<int64_t>(gen_count_out);
                Json::Object md;
                md["type"] = "message_delta";
                md["delta"] = std::move(d);
                md["usage"] = std::move(u);
                deferred_final_sse += "event: message_delta\ndata: ";
                Json(std::move(md)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                Json::Object ms;
                ms["type"] = "message_stop";
                deferred_final_sse += "event: message_stop\ndata: ";
                Json(std::move(ms)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Array content_blocks;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = blk.text;
                    tb["signature"] = "mometal";
                    content_blocks.push_back(Json(std::move(tb)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object tx;
                    tx["type"] = "text";
                    tx["text"] = blk.text;
                    content_blocks.push_back(Json(std::move(tx)));
                } else {
                    Json input_obj = Json(Json::Object{});
                    if (!blk.tool.arguments_json.empty()) {
                        try {
                            Json parsed = parse_json(blk.tool.arguments_json);
                            if (parsed.is_object()) input_obj = std::move(parsed);
                        } catch (...) {}
                    }
                    Json::Object tu;
                    tu["type"] = "tool_use";
                    tu["id"] = blk.tool.id;
                    tu["name"] = blk.tool.name;
                    tu["input"] = std::move(input_obj);
                    content_blocks.push_back(Json(std::move(tu)));
                }
            }
            Json::Object u;
            u["input_tokens"] = anth_uncached_in;
            u["cache_creation_input_tokens"] = anth_cache_create;
            u["cache_read_input_tokens"] = anth_cache_read;
            u["output_tokens"] = static_cast<int64_t>(gen_count_out);

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["type"] = "message";
            resp["role"] = "assistant";
            resp["model"] = resp_model_id;
            resp["content"] = std::move(content_blocks);
            resp["stop_reason"] = anth_stop_reason;
            if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                resp["stop_sequence"] = matched_stop_seq_out;
            } else {
                resp["stop_sequence"] = nullptr;
            }
            resp["usage"] = std::move(u);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    } else {
        Json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["completion_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        if (is_chat || start_idx_out > 0) {
            Json::Object pd;
            pd["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            usage["prompt_tokens_details"] = std::move(pd);
        }

        if (stream) {
            if (conn_ok) {
                Json::Object ch;
                ch["index"] = 0;
                if (is_chat) ch["delta"] = Json::Object{};
                else ch["text"] = "";
                ch["finish_reason"] = finish_reason_out;
                Json::Array choices;
                choices.push_back(Json(std::move(ch)));
                Json::Object end_chunk;
                end_chunk["id"] = req_id_out;
                end_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                end_chunk["created"] = created_out;
                end_chunk["model"] = st.model_id;
                end_chunk["choices"] = std::move(choices);
                deferred_final_sse += "data: ";
                Json(std::move(end_chunk)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                if (include_usage) {
                    Json::Object usage_chunk;
                    usage_chunk["id"] = req_id_out;
                    usage_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    usage_chunk["created"] = created_out;
                    usage_chunk["model"] = st.model_id;
                    usage_chunk["choices"] = Json::Array{};
                    usage_chunk["usage"] = std::move(usage);
                    deferred_final_sse += "data: ";
                    Json(std::move(usage_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }
                deferred_final_sse += "data: [DONE]\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Object ch;
            ch["index"] = 0;
            ch["finish_reason"] = finish_reason_out;
            if (is_chat) {
                Json::Object msg;
                msg["role"] = "assistant";
                msg["content"] = (full_content_out.empty() && !emitted_tools_out.empty()) ? Json(nullptr) : Json(full_content_out);
                if (!full_reasoning_out.empty()) msg["reasoning_content"] = full_reasoning_out;
                if (!emitted_tools_out.empty()) {
                    Json::Array tcs;
                    for (const auto& tc : emitted_tools_out) {
                        Json::Object fn;
                        fn["name"] = tc.name;
                        fn["arguments"] = tc.arguments_json;
                        Json::Object jtc;
                        jtc["id"] = tc.id;
                        jtc["type"] = "function";
                        jtc["function"] = std::move(fn);
                        tcs.push_back(Json(std::move(jtc)));
                    }
                    msg["tool_calls"] = std::move(tcs);
                }
                ch["message"] = std::move(msg);
            } else {
                ch["text"] = full_content_out;
            }
            Json::Array choices;
            choices.push_back(Json(std::move(ch)));

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = is_chat ? "chat.completion" : "text_completion";
            resp["created"] = created_out;
            resp["model"] = st.model_id;
            resp["choices"] = std::move(choices);
            resp["usage"] = std::move(usage);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    }
    return true;
}

// Idle HTTP/1.1 Keep-Alive connection pool handed back to the kqueue event loop so idle
// keep-alive peers hold zero worker threads while waiting for their next request.
struct IdleKeepAlivePool {
    struct Entry {
        int fd = -1;
        int req_count = 0;
        SteadyClock::time_point idle_since{};
    };
    int kq_fd = -1;
    std::mutex mtx;
    std::vector<Entry> pending_register;
    size_t tracked_count = 0;
    bool closing = false;

    bool park(int& fd, int req_count) {
#ifdef MOMETAL_USE_KQUEUE
        if (fd < 0 || kq_fd < 0) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || tracked_count >= static_cast<size_t>(MAX_IDLE_KEEPALIVE_CONNS)) {
                return false;
            }
            pending_register.push_back(Entry{fd, req_count, SteadyClock::now()});
            ++tracked_count;
            fd = -1; // Ownership transferred to kqueue loop.
        }
        struct kevent ev{};
        EV_SET(&ev, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        (void)kevent(kq_fd, &ev, 1, nullptr, 0, nullptr);
        return true;
#else
        (void)fd;
        (void)req_count;
        return false;
#endif
    }
};

void handle_connection(ServerState& st, int fd, bool allow_keep_alive = false,
                       IdleKeepAlivePool* idle_pool = nullptr, int initial_req_count = 0) {
    struct ConnGuard {
        ServerState& st;
        int& fd;
        ~ConnGuard() {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            st.active_conns.fetch_sub(1, std::memory_order_acq_rel);
        }
    } conn_guard{st, fd};

    std::string rx_carry;
    int req_count = initial_req_count;

    while (fd >= 0 && !g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::string method, path, body, err_msg;
        int err_status = 0;
        bool client_keep_alive = false;
        bool clean_eof = false;
        RequestHeaders req_hdr;
        HttpBodyState body_st;

        auto send_read_err = [&](const std::string& cors_hdr = {}) {
            if (err_status != 0) {
                const char* stxt = (err_status == 413) ? "Payload Too Large"
                                 : (err_status == 431) ? "Request Header Fields Too Large"
                                 : (err_status == 417) ? "Expectation Failed"
                                 : (err_status == 408) ? "Request Timeout"
                                 : (err_status == 503) ? "Service Unavailable"
                                 : "Bad Request";
                send_json_response(fd, err_status, stxt, make_openai_error_json(err_msg), cors_hdr);
                drain_and_halfclose_on_error(fd);
            }
        };

        const int hdr_timeout_ms = (req_count > initial_req_count) ? 5000 : 15000;
        if (!read_http_headers(fd, rx_carry, method, path, req_hdr, body_st, err_status, err_msg,
                               client_keep_alive, hdr_timeout_ms, &clean_eof)) {
            if (!clean_eof) send_read_err();
            return;
        }
        ++req_count;

        // Refuse web pages and unauthenticated callers before reading any request body or sending 100 Continue.
        const std::string cors = allowed_cors_origin(st.cfg, req_hdr.origin);
        if (!is_allowed_host_header(st.cfg, req_hdr.host)) {
            send_json_response(fd, 403, "Forbidden", make_openai_error_json(
                "Host header '" + req_hdr.host + "' is not allowed while the server listens on a loopback address"));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (!req_hdr.origin.empty() && cors.empty()) {
            send_json_response(fd, 403, "Forbidden", make_openai_error_json(
                "Origin '" + req_hdr.origin + "' is not allowed; start the server with --cors-origin to allow it"));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (method != "OPTIONS" && !has_valid_api_key(st.cfg, req_hdr)) {
            send_json_response(fd, 401, "Unauthorized",
                               make_openai_error_json("missing or invalid API key", "authentication_error"), cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        const bool can_keep_alive = allow_keep_alive && client_keep_alive &&
                                    (req_count < MAX_KEEPALIVE_REQUESTS) &&
                                    !g_shutdown_requested.load(std::memory_order_relaxed);

        auto finish_or_park_keepalive = [&](bool sent_ok, bool resp_ka) -> bool {
            if (!sent_ok || !resp_ka || g_shutdown_requested.load(std::memory_order_relaxed)) {
                return false; // close connection
            }
            if (!rx_carry.empty()) {
                return true; // pipelined bytes already buffered: serve next request immediately
            }
            if (idle_pool && idle_pool->park(fd, req_count)) {
                return false; // parked on kqueue; worker exits immediately
            }
            return true; // standalone keep-alive loop (e.g. serve_single_http_connection)
        };

        // Strip optional ?query string from route path
        std::string route = path;
        size_t qm = route.find('?');
        if (qm != std::string::npos) route.resize(qm);

        if (method == "OPTIONS") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            std::string resp = "HTTP/1.1 204 No Content\r\n";
            if (!cors.empty()) {
                // Allow the headers the client says it will send: SDKs add their own (x-stainless-*, anthropic-*).
                const std::string allow_hdrs = sanitize_cors_request_headers(req_hdr.cors_request_headers);
                resp += cors_header_lines(cors);
                resp += "Access-Control-Allow-Headers: " +
                        (allow_hdrs.empty() ? std::string("Content-Type, Authorization, X-API-Key")
                                            : allow_hdrs) + "\r\n";
                resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
                resp += "Access-Control-Max-Age: 600\r\n";
            }
            resp += "Content-Length: 0\r\n";
            resp += ka ? ("Connection: keep-alive\r\nKeep-Alive: timeout=" +
                          std::to_string(KEEPALIVE_IDLE_TIMEOUT_SEC) + ", max=" +
                          std::to_string(MAX_KEEPALIVE_REQUESTS) + "\r\n\r\n")
                       : "Connection: close\r\n\r\n";
            const bool ok = send_str(fd, resp);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/health") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_health(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/v1/models") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_models(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        const bool is_count_tokens = (method == "POST" && route == "/v1/messages/count_tokens");
        const bool is_prewarm = (method == "POST" && (route == "/v1/messages/prewarm" || route == "/v1/prewarm"));
        const bool is_gen = (method == "POST" &&
                             (route == "/v1/chat/completions" || route == "/v1/completions" || route == "/v1/messages"));
        if (!is_count_tokens && !is_prewarm && !is_gen) {
            send_json_response(fd, 404, "Not Found", make_openai_error_json("not found", "invalid_request_error"), cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        struct BodyBudgetGuard {
            std::atomic<size_t>& counter;
            size_t reserved = 0;
            void release() {
                if (reserved > 0) {
                    counter.fetch_sub(reserved, std::memory_order_acq_rel);
                    reserved = 0;
                }
            }
            ~BodyBudgetGuard() { release(); }
        } body_budget{st.inflight_body_bytes, 0};

        if (!read_http_body(fd, body_st, body, rx_carry, err_status, err_msg,
                            &st.inflight_body_bytes, ServerState::MAX_TOTAL_INFLIGHT_BODY_BYTES,
                            &body_budget.reserved)) {
            send_read_err(cors);
            return;
        }

        if (is_count_tokens) {
            const bool ok = handle_count_tokens(st, fd, body, cors, can_keep_alive);
            body_budget.release();
            if (!finish_or_park_keepalive(ok, can_keep_alive)) return;
            continue;
        }

        // Prewarm endpoints (Anthropic and OpenAI request schemas)
        if (is_prewarm) {
            bool prewarm_ok = true;
            handle_prewarm_request(st, fd, body, route == "/v1/messages/prewarm", client_keep_alive,
                                   cors, can_keep_alive, prewarm_ok);
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            if (!finish_or_park_keepalive(prewarm_ok, can_keep_alive)) return;
            continue;
        }

        const ApiMode api_mode = (route == "/v1/messages") ? ApiMode::ANTHROPIC_MESSAGES
                               : ((route == "/v1/chat/completions") ? ApiMode::OPENAI_CHAT
                                                                    : ApiMode::OPENAI_COMPLETION);
        GenerationRequest gen(st, fd, api_mode, client_keep_alive, can_keep_alive, cors);
        bool parsed_ok = false;
        try {
            parsed_ok = gen.parse(body);
            body_budget.release();
            if (!parsed_ok) {
                // Validation 400 error was already sent; keep connection alive if negotiated.
                if (!finish_or_park_keepalive(true, can_keep_alive)) return;
                continue;
            }
            if (!gen.run_locked() || !gen.send_response()) return;
        } catch (const std::exception& ex) {
            body_budget.release();
            std::fprintf(stderr, "[mometal] GPU/inference fault on %s: %s (resetting model state)\n",
                         route.c_str(), ex.what());
            {
                std::lock_guard<std::mutex> lk(st.infer_mtx);
                try { reset_model_state(st); } catch (...) {}
            }
            // Only send an HTTP 503 response if headers were not already written (never corrupt an open SSE stream).
            if (fd >= 0 && !gen.headers_sent) {
                const std::string err_body = gen.is_anthropic
                    ? make_anthropic_error_json(std::string("GPU inference fault: ") + ex.what(), "overloaded_error")
                    : make_openai_error_json(std::string("GPU inference fault: ") + ex.what(), "server_error");
                send_json_response(fd, 503, "Service Unavailable", err_body, cors);
                drain_and_halfclose_on_error(fd);
            }
            return;
        }

        const bool keep_after_gen = can_keep_alive && gen.conn_ok && !gen.stream && !gen.has_deferred_error;
        bool parked_or_closed = false;
        if (keep_after_gen) {
            if (rx_carry.empty() && idle_pool && idle_pool->park(fd, req_count)) {
                parked_or_closed = true;
            }
        } else {
            // Close the client socket before the optional disk checkpoint below.
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            parked_or_closed = true;
        }

        if (gen.want_disk_save && gen.conn_ok &&
            st.urgent_requests.load(std::memory_order_acquire) == 0 &&
            !g_shutdown_requested.load(std::memory_order_relaxed)) {
            std::unique_lock<std::mutex> dlk(st.infer_mtx, std::try_to_lock);
            if (dlk.owns_lock() &&
                st.urgent_requests.load(std::memory_order_acquire) == 0 &&
                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                try {
                    st.disk_cache.save(st.model, st.state_tokens, st.state_image_hashes,
                                       /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] disk cache save failed: %s\n", ex.what());
                } catch (...) {}
            }
        }

        if (parked_or_closed) return;
    }
}

void validate_cors_origin_config(const std::string& cors_origin) {
    for (unsigned char c : cors_origin) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::runtime_error("cors_origin must not contain CR, LF, or NUL characters");
        }
    }
}

} // namespace

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg) {
    validate_cors_origin_config(cfg.cors_origin);
    if (cfg.port < 0 || cfg.port > 65535) {
        throw std::runtime_error("Invalid port: " + std::to_string(cfg.port));
    }
    signal(SIGPIPE, SIG_IGN);
    g_shutdown_requested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART, so kevent()/poll() returns on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::string bind_host_str = cfg.host;
    if (bind_host_str.size() >= 2 && bind_host_str.front() == '[' && bind_host_str.back() == ']') {
        bind_host_str = bind_host_str.substr(1, bind_host_str.size() - 2);
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port_str = std::to_string(cfg.port);
    addrinfo* res = nullptr;
    int gai_rc = getaddrinfo(bind_host_str.empty() ? nullptr : bind_host_str.c_str(),
                             port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || res == nullptr) {
        throw std::runtime_error("Invalid host '" + cfg.host + "': " + gai_strerror(gai_rc));
    }
    struct AddrInfoGuard {
        addrinfo* p = nullptr;
        ~AddrInfoGuard() { if (p != nullptr) freeaddrinfo(p); }
    } ai_guard{res};

    int srv = -1;
    int last_err = 0;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int s = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s < 0) {
            last_err = errno;
            continue;
        }
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (fcntl(s, F_SETFD, FD_CLOEXEC) != 0) {
            // Best effort
        }
        int fl = fcntl(s, F_GETFL, 0);
        if (fl >= 0) fcntl(s, F_SETFL, fl | O_NONBLOCK);
        if (bind(s, rp->ai_addr, rp->ai_addrlen) == 0) {
            srv = s;
            break;
        }
        last_err = errno;
        close(s);
    }
    if (srv < 0) {
        throw std::runtime_error("bind() failed on " + cfg.host + ":" + port_str +
                                 " (" + std::strerror(last_err) + ")");
    }
    struct SrvFdGuard {
        int& fd;
        ~SrvFdGuard() { if (fd >= 0) { close(fd); fd = -1; } }
    } srv_guard{srv};

    if (listen(srv, 64) < 0) {
        throw std::runtime_error("listen() failed (" + std::string(std::strerror(errno)) + ")");
    }

    // One token at startup, so the mmapped weights are paged in before the first request.
    {
        auto tw0 = std::chrono::steady_clock::now();
        const int warm_tok = (model.info().vocab_size > 100) ? 100 : 0;
        model.forward_greedy(warm_tok);
        model.reset();
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[mometal] GPU warmup complete in %.1f ms\n", w_ms);
    }

    std::string model_id = cfg.model_id.empty() ? model.info().model_dir : cfg.model_id;
    const bool is_ipv6_lit = (bind_host_str.find(':') != std::string::npos);
    std::fprintf(stderr, "[mometal] Serving %s (%s) on http://%s%s%s:%d\n",
                 model_id.c_str(), model.info().arch.c_str(),
                 is_ipv6_lit ? "[" : "", bind_host_str.c_str(), is_ipv6_lit ? "]" : "", cfg.port);

    struct WorkerGate {
        std::mutex mtx;
        std::condition_variable cv;
        int live_threads = 0;
    };
    auto worker_gate = std::make_shared<WorkerGate>();
    auto st = std::make_shared<ServerState>(model, tok, cfg, model_id);
    auto idle_pool = std::make_shared<IdleKeepAlivePool>();
    if (st->disk_cache.enabled()) {
        std::fprintf(stderr, "[mometal] Disk prefix cache enabled: %s (min %d tokens)\n",
                     cfg.cache_dir.c_str(), cfg.min_disk_cache_tokens);
    }

    int kq = -1;
#ifdef MOMETAL_USE_KQUEUE
    kq = kqueue();
    if (kq >= 0) {
        fcntl(kq, F_SETFD, FD_CLOEXEC);
        struct kevent init_evs[2]{};
        EV_SET(&init_evs[0], static_cast<uintptr_t>(srv), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        EV_SET(&init_evs[1], 1, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(kq, init_evs, 2, nullptr, 0, nullptr) != 0) {
            close(kq);
            kq = -1;
        }
    }
    idle_pool->kq_fd = kq;
#endif
    std::unordered_map<int, IdleKeepAlivePool::Entry> idle_map;

    struct KeepWarmControl {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
    };
    auto kw_ctrl = std::make_shared<KeepWarmControl>();
    std::thread keep_warm_thread;

    // Joins the keep-warm thread, closes idle keep-alive sockets, and waits for every worker before
    // `model` and `tok` go out of scope, also when an exception unwinds out of the accept loop.
    struct ServerShutdownGuard {
        int& srv_fd;
        int& kq_fd;
        std::shared_ptr<IdleKeepAlivePool>& pool;
        std::unordered_map<int, IdleKeepAlivePool::Entry>& imap;
        std::shared_ptr<WorkerGate>& gate;
        std::shared_ptr<KeepWarmControl>& kw;
        std::thread& kw_thr;
        std::shared_ptr<ServerState>& state;
        Model& model_ref;
        bool completed = false;
        void teardown() {
            g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (srv_fd >= 0) { close(srv_fd); srv_fd = -1; }
            {
                std::lock_guard<std::mutex> lk(kw->mtx);
                kw->stop = true;
            }
            kw->cv.notify_all();
            if (kw_thr.joinable()) kw_thr.join();
            {
                std::lock_guard<std::mutex> lk(pool->mtx);
                pool->closing = true;
                for (auto& e : pool->pending_register) {
                    if (e.fd >= 0) close(e.fd);
                }
                pool->pending_register.clear();
                pool->tracked_count = 0;
            }
            for (auto& kv : imap) {
                if (kv.first >= 0) close(kv.first);
            }
            imap.clear();
            {
                std::unique_lock<std::mutex> lk(gate->mtx);
                gate->cv.wait(lk, [&]() { return gate->live_threads == 0; });
            }
            if (kq_fd >= 0) { close(kq_fd); kq_fd = -1; }
            state.reset();
            try { model_ref.wait_pending_save(); } catch (...) {}
        }
        ~ServerShutdownGuard() {
            if (!completed) teardown();
        }
    } shutdown_guard{srv, kq, idle_pool, idle_map, worker_gate, kw_ctrl, keep_warm_thread, st, model};

    // Keep-warm pings run on their own thread, so the event loop does not wait on Metal or the ANE.
    if (cfg.enable_keep_warm) {
        keep_warm_thread = std::thread([st, kw_ctrl]() {
            int64_t last_keep_warm_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::unique_lock<std::mutex> kw_lk(kw_ctrl->mtx);
            while (!kw_ctrl->stop && !g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t idle_ms = std::max<int64_t>(0, (now_ns - end_ns) / 1000000ll);
                // The thread wakes every 200 ms for 60 s after the last request ended, then every 1 s. keep_warm()
                // runs at most every 750 ms in those 60 s, then every 15 s, and not at all after 15 minutes idle.
                const int sleep_ms = (idle_ms < 60000ll) ? 200 : 1000;
                kw_ctrl->cv.wait_for(kw_lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed);
                });
                if (kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed)) break;
                if (st->urgent_requests.load(std::memory_order_acquire) > 0) continue;

                const int64_t wake_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t wake_end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t wake_idle_ms = (wake_ns - wake_end_ns) / 1000000ll;
                if (wake_idle_ms >= 0 && wake_idle_ms < 900000ll) {
                    const int64_t kw_period_ms = (wake_idle_ms < 60000ll) ? 750ll : 15000ll;
                    const int64_t since_kw_ms = (wake_ns - last_keep_warm_ns) / 1000000ll;
                    if (since_kw_ms >= kw_period_ms && wake_idle_ms >= kw_period_ms) {
                        kw_lk.unlock();
                        {
                            std::unique_lock<std::mutex> lk(st->infer_mtx, std::try_to_lock);
                            if (lk.owns_lock() &&
                                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                                st->urgent_requests.load(std::memory_order_acquire) == 0) {
                                last_keep_warm_ns = wake_ns;
                                try {
                                    st->model.keep_warm();
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed: %s\n", ex.what());
                                } catch (...) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed with unknown error\n");
                                }
                            }
                        }
                        kw_lk.lock();
                    }
                }
            }
        });
    }

    auto dispatch_worker = [&](int fd, int prev_reqs) {
        // Over the connection limit: reply 503 with a 200 ms send timeout, so the event loop is not held up.
        if (st->active_conns.fetch_add(1, std::memory_order_acq_rel) >= MAX_ACTIVE_CONNS) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            send_json_response(fd, 503, "Service Unavailable",
                               make_openai_error_json("too many active connections", "server_error"),
                               {}, /*head_only=*/false, /*timeout_ms=*/200);
            close(fd);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            ++worker_gate->live_threads;
        }
        try {
            IdleKeepAlivePool* pool_ptr = (kq >= 0) ? idle_pool.get() : nullptr;
            std::thread([st, worker_gate, idle_pool, pool_ptr, fd, prev_reqs]() mutable {
                struct WorkerExitGuard {
                    std::shared_ptr<ServerState>& state;
                    std::shared_ptr<WorkerGate>& gate;
                    ~WorkerExitGuard() {
                        // Release ServerState before signaling exit, so run_http_server does not return
                        // while a detached thread still holds a reference to model, tok or disk_cache.
                        state.reset();
                        std::lock_guard<std::mutex> lk(gate->mtx);
                        if (--gate->live_threads == 0) {
                            gate->cv.notify_all();
                        }
                    }
                } exit_guard{st, worker_gate};

                try {
                    handle_connection(*st, fd, /*allow_keep_alive=*/true, pool_ptr, prev_reqs);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] Unhandled connection exception: %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[mometal] Unhandled unknown connection exception\n");
                }
            }).detach();
        } catch (...) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            close(fd);
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            if (--worker_gate->live_threads == 0) {
                worker_gate->cv.notify_all();
            }
        }
    };

    auto accept_ready_clients = [&]() {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            sockaddr_storage cli{};
            socklen_t cli_len = sizeof(cli);
            int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &cli_len);
            if (fd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                break;
            }
            fcntl(fd, F_SETFD, FD_CLOEXEC);
            int nodelay = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            timeval rtv{15, 0};
            timeval stv{30, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            dispatch_worker(fd, /*prev_reqs=*/0);
        }
    };

#ifdef MOMETAL_USE_KQUEUE
    if (kq >= 0) {
        constexpr int kMaxEvents = 64;
        struct kevent events[kMaxEvents];
        const struct timespec ts{0, 250000000L}; // 250 ms tick for idle keep-alive sweeps & shutdown checks

        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            // Register any keep-alive sockets newly parked by workers.
            {
                std::vector<IdleKeepAlivePool::Entry> to_add;
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    to_add.swap(idle_pool->pending_register);
                }
                for (const auto& entry : to_add) {
                    struct kevent reg{};
                    EV_SET(&reg, static_cast<uintptr_t>(entry.fd), EVFILT_READ,
                           EV_ADD | EV_ENABLE | EV_ONESHOT, 0, 0, nullptr);
                    if (kevent(kq, &reg, 1, nullptr, 0, nullptr) == 0) {
                        idle_map[entry.fd] = entry;
                    } else {
                        close(entry.fd);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    }
                }
            }

            // Expire idle keep-alive sockets older than KEEPALIVE_IDLE_TIMEOUT_SEC.
            if (!idle_map.empty()) {
                const auto now = SteadyClock::now();
                for (auto it = idle_map.begin(); it != idle_map.end(); ) {
                    if (now - it->second.idle_since >= std::chrono::seconds(KEEPALIVE_IDLE_TIMEOUT_SEC)) {
                        const int exp_fd = it->first;
                        struct kevent del{};
                        EV_SET(&del, static_cast<uintptr_t>(exp_fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
                        (void)kevent(kq, &del, 1, nullptr, 0, nullptr);
                        close(exp_fd);
                        it = idle_map.erase(it);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    } else {
                        ++it;
                    }
                }
            }

            const int nev = kevent(kq, nullptr, 0, events, kMaxEvents, &ts);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (nev <= 0) continue;

            for (int i = 0; i < nev; ++i) {
                const struct kevent& ev = events[i];
                if (ev.filter == EVFILT_USER) continue;
                const int ev_fd = static_cast<int>(ev.ident);
                if (ev_fd == srv) {
                    accept_ready_clients();
                    continue;
                }
                auto it = idle_map.find(ev_fd);
                if (it == idle_map.end()) continue;
                const int prev_reqs = it->second.req_count;
                idle_map.erase(it);
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                }
                if ((ev.flags & EV_EOF) && ev.data == 0) {
                    close(ev_fd);
                } else {
                    dispatch_worker(ev_fd, prev_reqs);
                }
            }
        }
    } else
#endif
    {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            pollfd pfd{};
            pfd.fd = srv;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 250);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (pr <= 0) continue;
            accept_ready_clients();
        }
    }

    int pending = st->active_conns.load(std::memory_order_acquire);
    std::fprintf(stderr, "\n[mometal] Shutting down gracefully (%d active connection(s))...\n", pending);
    shutdown_guard.teardown();
    shutdown_guard.completed = true;
    std::fprintf(stderr, "[mometal] Shutdown complete.\n");
}

void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg,
                                  int client_fd, bool allow_keep_alive) {
    if (client_fd < 0) return;
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) close(fd); }
    } fd_guard{client_fd};
    validate_cors_origin_config(cfg.cors_origin);
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    std::string model_id = cfg.model_id.empty() ? "mometal" : cfg.model_id;
    ServerState st(model, tok, cfg, model_id);
    st.active_conns.fetch_add(1, std::memory_order_acq_rel);
    fd_guard.fd = -1; // handle_connection's ConnGuard owns client_fd from here on
    handle_connection(st, client_fd, allow_keep_alive, /*idle_pool=*/nullptr, /*initial_req_count=*/0);
    model.wait_pending_save();
}

} // namespace mi
