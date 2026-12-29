#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <string_view>

namespace extensa::server {
// Original fast path for short reasoning cycles.
// A bytewise match also catches cycles split differently by the tokenizer.
inline std::size_t reasoning_cycle(std::string_view text) {
    constexpr std::size_t minimum = 384, copies = 16, max_period = 192;
    if (text.size() < minimum) return 0;
    const auto limit = std::min(max_period, text.size() / copies);
    for (std::size_t p = 1; p <= limit; ++p) {
        if (text.back() != text[text.size()-1-p]) continue;
        const auto span = std::max(minimum, copies*p);
        const auto tail = text.substr(text.size()-span);
        if (tail.substr(p) == tail.substr(0,span-p)) return p;
    }
    return 0;
}

enum class LoopChannel { Thinking, Tool, Answer };

// Per-request scratch. Z on reversed bytes measures EXACT matching suffixes at
// every distance in linear time, without storing any extra copy of user text.
class OutputCycleGuard {
    std::vector<std::uint32_t> z_;
public:
    std::size_t detect(std::string_view text, LoopChannel ch, bool long_scan) {
        const bool thinking = ch == LoopChannel::Thinking;
        if (thinking) {
            if (auto p = reasoning_cycle(text)) return p;
        }
        const std::size_t floor = thinking ? 1152 : ch == LoopChannel::Tool ? 4096 : 6144;
        if (text.size() < floor) return 0;
        const std::size_t limit = long_scan ? 49152 : 2048;
        const std::size_t n = std::min<std::size_t>(text.size(), long_scan ? 196608 : 32768);
        const char* end = text.data() + text.size();
        const std::size_t last = std::min(limit, n / 3);
        if (z_.size() <= last) z_.resize(last + 1);
        std::size_t left = 0, right = 0;
        for (std::size_t p = 1; p <= last; ++p) {
            std::size_t len = p < right ? std::min<std::size_t>(right-p,z_[p-left]) : 0;
            while (p+len < n && *(end-1-len) == *(end-1-p-len)) ++len;
            z_[p] = static_cast<std::uint32_t>(len);
            if (p+len > right) { left = p; right = p+len; }
            // Require many copies for small motifs and a larger evidence
            // window for user-visible prose. Never match just two passages.
            const std::size_t copies = p <= 2048 ? (thinking ? 6 : ch == LoopChannel::Tool ? 12 : 16)
                : p <= 4096 ? (thinking ? 4 : 8) : (thinking ? 3 : 4);
            if (len + p >= std::max(floor, copies*p)) return p;
        }
        return 0;
    }
};
}  // namespace extensa::server
