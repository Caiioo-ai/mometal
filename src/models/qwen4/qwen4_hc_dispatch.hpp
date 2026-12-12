#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace q4m::hc_detail {

constexpr uint32_t HC_MAX_MR = 4u;

enum HcRole : int {
    HC_TILE = 0, HC_INJECT,
    HC_DOWNV_C1, HC_DOWNV_C2, HC_DOWNV_C3, HC_DOWNV_C4,
    HC_DOWNV_F1, HC_DOWNV_F2, HC_DOWNV_F3, HC_DOWNV_F4,
    HC_UPV1, HC_UPV2, HC_UPV3, HC_UPV4,
    HC_NORM_C, HC_NORM_F, HC_DOWN_MM_S, HC_REDUCE, HC_UP_MM_S,
    HC_NORM_CI,
    HC_DOWN_T, HC_UP_T,
    HC_NORM_M8, HC_NORM_CI8, HC_DOWN_C8, HC_DOWN_F8, HC_UP_M8,
    HC_DOWN_T288_C8, HC_DOWN_T288_F8, HC_UP_T288_M8,
    HC_COUNT
};

// Clamping threads would skip parts of the reduction. Only multi-row GEMVs have
// a narrower equivalent. Keep the one-row pair and the regular kernels mandatory.
inline bool hc_fits(int role, bool aligned, uint32_t scheme, uint64_t limit, uint32_t required) {
    if (limit >= required) return true;
    if ((role >= HC_DOWNV_C2 && role <= HC_DOWNV_C4) || (role >= HC_DOWNV_F2 && role <= HC_DOWNV_F4) ||
        (role >= HC_UPV2 && role <= HC_UPV4)) return false;
    throw std::runtime_error("HyperConn: pipeline role " + std::to_string(role) +
                             (aligned ? " (aligned)" : " (unaligned)") + ", scheme " + std::to_string(scheme) +
                             " allows " + std::to_string(limit) + " threads, needs " + std::to_string(required));
}

// Both projections must support the same block width. Avoid extra pipeline
// lookups for single-token decode, whose mandatory pipelines are checked on use.
template <class Available>
uint32_t hc_small_rows(uint32_t want, bool combine, Available available) {
    for (; want > 1u; --want) {
        const int offset = static_cast<int>(want - 1u);
        if (available((combine ? HC_DOWNV_C1 : HC_DOWNV_F1) + offset, true) &&
            available(HC_UPV1 + offset, false)) break;
    }
    return want;
}

}  // namespace q4m::hc_detail
