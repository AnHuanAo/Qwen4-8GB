// Modified from Extensa by Qwen4-8GB contributors. See THIRD_PARTY.md.
#pragma once

#include <cstdint>

namespace extensa {

struct CancelCheck {
    bool (*fn)(void*){nullptr};
    void* ctx{nullptr};
    bool is_cancelled() const { return fn && fn(ctx); }
    void (*progress_fn)(void*, uint32_t, bool){nullptr};
    void report(uint32_t position, bool rollback=false) const {
        if (progress_fn) progress_fn(ctx, position, rollback);
    }
};

struct SamplingParams {
    float temperature{0.0f};
    float top_p{0.95f};
    int32_t top_k{40};
    float repetition_penalty{1.0f};
    uint64_t seed{42};
};

}  // namespace extensa
