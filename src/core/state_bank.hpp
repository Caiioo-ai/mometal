#pragma once

#include "memory_governor.hpp"
#include "radix_kv.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace mi {

// Compile-time invariants locking the 32-slab 1M-token RadixKvPool schedule across host and MSL shaders.
static_assert(RadixKvPool::MAX_SLABS == 32u, "RadixKvPool::MAX_SLABS must be 32 (lockstep with MSL KvSlabTable)");

constexpr uint32_t kv_slab_schedule_total_pages() noexcept {
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        sum += RadixKvPool::SLAB_SCHEDULE[i];
    }
    return sum;
}

constexpr uint32_t kv_slab_schedule_max_pages() noexcept {
    uint32_t mx = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        if (RadixKvPool::SLAB_SCHEDULE[i] > mx) mx = RadixKvPool::SLAB_SCHEDULE[i];
    }
    return mx;
}

static_assert(kv_slab_schedule_total_pages() * RadixKvPool::PAGE_TOK == 1048576u,
              "32-slab KV schedule must total exactly 1,048,576 tokens (1M)");
static_assert(kv_slab_schedule_max_pages() <= 1536u,
              "Max single KV slab must stay <= 1536 pages (49,152 tokens) to avoid 2.5 GiB allocation spikes");

namespace state_bank {

// Computes the maximum RAM snapshot ring size permitted by the unified MemoryGovernor budget.
// Returns 0 when the host RAM tier disallows dirty RAM snapshots (<=16 GiB) or under CRITICAL pressure.
inline size_t max_snapshot_slots(uint64_t recommended_max_ws, size_t slot_bytes, size_t hard_cap) noexcept {
    const auto budgets = MemoryGovernor::compute_budgets(recommended_max_ws);
    if (budgets.snapshot_dirty_cap_bytes == 0u ||
        MemoryGovernor::instance().pressure() >= MemoryPressureLevel::CRITICAL) {
        return 0u;
    }
    if (slot_bytes == 0u) return hard_cap;
    return std::clamp<size_t>(budgets.snapshot_dirty_cap_bytes / slot_bytes, 1u, hard_cap);
}

// Computes the total GPU RAM byte budget for models whose RAM snapshots store KV state monolithically
// (e.g. Inkling2Model) rather than zero-copy sharing pages via RadixKvPool.
// - On <=16 GiB Macs (`snapshot_dirty_cap_bytes == 0`) or CRITICAL pressure: returns 0.
// - Under WARN pressure: clamps to the conservative `snapshot_dirty_cap_bytes`.
// - Under NORMAL pressure: grants up to 30% of remaining GPU working-set headroom beyond mapped
//   weights, live KV, and a 2 GiB safety reserve, clamped to [snapshot_dirty_cap_bytes, 6 GiB] and
//   never exceeding 50% of live available host RAM.
inline size_t monolithic_ram_snapshot_budget_bytes(uint64_t recommended_max_ws,
                                                   size_t mapped_weight_bytes,
                                                   size_t live_kv_bytes,
                                                   MemoryPressureLevel pressure) noexcept {
    if (pressure >= MemoryPressureLevel::CRITICAL) return 0u;
    const auto budgets = MemoryGovernor::compute_budgets(recommended_max_ws);
    if (budgets.snapshot_dirty_cap_bytes == 0u) return 0u;
    if (pressure == MemoryPressureLevel::WARN) return budgets.snapshot_dirty_cap_bytes;

    const uint64_t ws = (recommended_max_ws > 0u)
        ? recommended_max_ws
        : (budgets.effective_ram_bytes * 2u / 3u);
    constexpr uint64_t kSafetyReserve = 2ull << 30u;
    const uint64_t used = static_cast<uint64_t>(mapped_weight_bytes) +
                          static_cast<uint64_t>(live_kv_bytes) + kSafetyReserve;
    const uint64_t headroom = (ws > used) ? (ws - used) : 0ull;
    const uint64_t headroom_share = (headroom * 30ull) / 100ull;

    constexpr uint64_t kHardCap = 6ull << 30u;
    uint64_t cap = std::max<uint64_t>(budgets.snapshot_dirty_cap_bytes, headroom_share);
    cap = std::min<uint64_t>(cap, kHardCap);

    // Bound by live host RAM availability on real hardware (skip under MOMETAL_SIMULATE_RAM_GB tests).
    if (std::getenv("MOMETAL_SIMULATE_RAM_GB") == nullptr) {
        const auto snap = vm::capture_snapshot();
        if (snap.available_ram_bytes > 0u) {
            cap = std::min<uint64_t>(cap, snap.available_ram_bytes / 2u);
        }
    }
    return static_cast<size_t>(cap);
}

// Number of completed RAM snapshots kept NonVolatile when the host is under NORMAL memory pressure.
// Under WARN or CRITICAL pressure (or on <=16 GiB tiers with no dirty snapshot budget), returns 0 so
// every idle snapshot buffer is marked MTLPurgeableStateVolatile immediately for macOS reclamation.
inline size_t hot_nonvolatile_snapshot_budget(uint64_t recommended_max_ws,
                                              MemoryPressureLevel pressure,
                                              size_t max_slots) noexcept {
    if (pressure != MemoryPressureLevel::NORMAL || max_slots == 0u) return 0u;
    const auto budgets = MemoryGovernor::compute_budgets(recommended_max_ws);
    if (budgets.snapshot_dirty_cap_bytes == 0u) return 0u;
    const size_t desired = (budgets.snapshot_dirty_cap_bytes >= (512ull << 20u)) ? 3u : 2u;
    return std::min(desired, max_slots);
}

// Selects completed snapshot slot indices to demote to MTLPurgeableStateVolatile while keeping the
// hottest `hot_keep` slots pinned NonVolatile (ranked by pin_priority desc, last_used_seq desc,
// position desc). When `hot_keep == 0`, returns every valid slot index.
template <typename Slot, typename IsValidFn>
inline std::vector<size_t> select_volatile_demotion_indices(const std::vector<Slot>& ring,
                                                            size_t hot_keep,
                                                            IsValidFn&& is_valid) {
    std::vector<size_t> active;
    active.reserve(ring.size());
    for (size_t i = 0; i < ring.size(); ++i) {
        if (is_valid(ring[i])) active.push_back(i);
    }
    if (hot_keep == 0u || active.size() <= hot_keep) {
        return (hot_keep == 0u) ? active : std::vector<size_t>{};
    }
    std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
        const auto& sa = ring[a];
        const auto& sb = ring[b];
        if (sa.pin_priority != sb.pin_priority) return sa.pin_priority > sb.pin_priority;
        if (sa.last_used_seq != sb.last_used_seq) return sa.last_used_seq > sb.last_used_seq;
        return sa.position > sb.position;
    });
    active.erase(active.begin(), active.begin() + static_cast<std::ptrdiff_t>(hot_keep));
    return active;
}

// Whether a prefill tail should split [cur_pos, N-1) + [N-1, N) so a safety RAM snapshot is taken
// at N-1 (strictly shorter than N). Any tail >= 2 tokens on prompts >= 32 tokens splits so models
// whose generation prompt ends with a mergeable delimiter token (e.g. Qwen4 `<think>\n` vs `\n\n`
// when a follow-up diverges) still hit N-1 instead of missing N by 1 token.
inline bool should_split_n_minus_1_snapshot(int tail_len, size_t prompt_len, bool last_tok_is_img) noexcept {
    return tail_len >= 2 && prompt_len >= 32u && !last_tok_is_img;
}

// Whether an explicit cache_control breakpoint sits at the prompt tail (within `tail_margin` tokens
// of `prompt_len`, e.g. the final user message after a per-turn volatile tail). When an earlier
// interior explicit cache_control breakpoint exists in the prompt, tail breakpoints serve only
// in-turn continuations (pin_priority=1, RAM-only) so they never evict the reusable cross-turn
// pre-volatile breakpoint (pin_priority=2) from RAM or disk.
inline bool is_prompt_tail_breakpoint(size_t bp, size_t prompt_len, size_t tail_margin = 64u) noexcept {
    return bp < prompt_len && (prompt_len - bp) <= tail_margin;
}

// Selects a target slot index in a snapshot ring:
//   1. Oldest invalidated slot first,
//   2. Appends a fresh slot up to `max_slots`,
//   3. Evicts the LRU slot of lowest `pin_priority`.
template <typename Slot, typename IsValidFn>
inline size_t select_capture_slot(std::vector<Slot>& ring, size_t max_slots, IsValidFn&& is_valid) {
    size_t target = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        if (!is_valid(ring[i])) {
            if (target == ring.size() || ring[i].last_used_seq < ring[target].last_used_seq) {
                target = i;
            }
        }
    }
    if (target != ring.size()) return target;
    if (ring.size() < max_slots) {
        ring.emplace_back();
        return ring.size() - 1u;
    }
    target = 0u;
    for (size_t i = 1u; i < ring.size(); ++i) {
        const auto& cur = ring[i];
        const auto& best = ring[target];
        if (cur.pin_priority < best.pin_priority ||
            (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq)) {
            target = i;
        }
    }
    return target;
}

// Selects the best victim snapshot to evict when reclaiming KV pages: prefers snapshots holding
// exclusive (refcnt == 1) pages, then lowest pin_priority, then oldest last_used_seq.
template <typename Slot, typename IsValidFn, typename HasExclusiveFn>
inline size_t select_kv_eviction_victim(const std::vector<Slot>& ring,
                                        IsValidFn&& is_valid,
                                        HasExclusiveFn&& has_exclusive) {
    size_t victim = ring.size();
    bool victim_excl = false;
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& s = ring[i];
        if (!is_valid(s)) continue;
        const bool excl = has_exclusive(s);
        if (victim == ring.size() ||
            (excl && !victim_excl) ||
            (excl == victim_excl &&
             (s.pin_priority < ring[victim].pin_priority ||
              (s.pin_priority == ring[victim].pin_priority &&
               s.last_used_seq < ring[victim].last_used_seq)))) {
            victim = i;
            victim_excl = excl;
        }
    }
    return victim;
}

// Checks multimodal span integrity: a prefix of length `prefix_pos` must not terminate inside
// an image-token run, and must contain exactly `expected_images` image-token runs.
inline bool prefix_image_spans_match(const std::vector<int>& target_tokens,
                                     int prefix_pos,
                                     int image_token_id,
                                     size_t expected_images) noexcept {
    if (image_token_id < 0) return true;
    if (prefix_pos <= 0 || static_cast<size_t>(prefix_pos) >= target_tokens.size()) return false;
    if (target_tokens[static_cast<size_t>(prefix_pos) - 1u] == image_token_id &&
        target_tokens[static_cast<size_t>(prefix_pos)] == image_token_id) {
        return false;
    }
    size_t spans = 0u;
    for (int k = 0; k < prefix_pos; ++k) {
        if (target_tokens[static_cast<size_t>(k)] == image_token_id &&
            (k == 0 || target_tokens[static_cast<size_t>(k - 1)] != image_token_id)) {
            ++spans;
        }
    }
    return spans == expected_images;
}

// Orders candidate restore slot indices by longest prefix first, breaking ties by most-recently-used.
template <typename Slot>
inline void sort_restore_candidates(const std::vector<Slot>& ring, std::vector<size_t>& cands) {
    std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
        const auto& sa = ring[a];
        const auto& sb = ring[b];
        if (sa.position != sb.position) return sa.position > sb.position;
        return sa.last_used_seq > sb.last_used_seq;
    });
}

#ifdef __OBJC__
// Mark an idle RAM snapshot's GPU state buffer Volatile after its capture blit finishes so macOS
// can reclaim its backing pages under memory pressure instead of swapping active model weights.
inline void mark_buffer_volatile(id buf) noexcept {
    if (buf == nil) return;
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateVolatile];
}

// Transition a snapshot buffer back to NonVolatile before restoring from it.
// Returns false if macOS already purged the buffer (MTLPurgeableStateEmpty), signaling that the
// snapshot must be discarded and the caller should fall back to disk/prefill.
inline bool pin_buffer_nonvolatile(id buf) noexcept {
    if (buf == nil) return true;
    MTLPurgeableState prev = [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateNonVolatile];
    return prev != MTLPurgeableStateEmpty;
}

// Explicitly discard and release a snapshot's GPU state buffer on eviction.
inline void discard_and_release_buffer(__strong id& buf) noexcept {
    if (buf == nil) return;
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateEmpty];
    buf = nil;
}

// Non-blocking poll of an async capture CB. If the CB finished with an error, calls `on_invalidate()`.
// Returns true if the slot remains valid (in-flight or completed cleanly).
template <typename InvalidateFn>
inline bool poll_capture_cb(__strong id& save_cb, InvalidateFn&& on_invalidate) {
    if (save_cb == nil) return true;
    id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)save_cb;
    if (scb.status < MTLCommandBufferStatusCompleted) return true;
    const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
    save_cb = nil;
    if (!ok) {
        on_invalidate();
        return false;
    }
    return true;
}

// Waits for a candidate's capture CB (if still in flight) and pins its GPU buffer NonVolatile.
// Calls `on_invalidate()` and returns false if either the capture failed or macOS purged the buffer.
template <typename InvalidateFn>
inline bool wait_and_pin_candidate(__strong id& save_cb, __strong id& state_buf, InvalidateFn&& on_invalidate) {
    if (save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        save_cb = nil;
        if (!ok) {
            on_invalidate();
            return false;
        }
    }
    if (state_buf != nil && !pin_buffer_nonvolatile(state_buf)) {
        on_invalidate();
        return false;
    }
    return true;
}
#endif

} // namespace state_bank

} // namespace mi
