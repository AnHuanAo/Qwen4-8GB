#pragma once
#include "kv15_rows.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace extensa::models::qwen4_moe::kv15 {
struct Counters {
#define KV15(name) std::atomic<uint64_t> name{};
#include "kv15_counters.def"
#undef KV15
};
inline constexpr uint32_t max_predictions=8;
inline constexpr uint16_t full=0xffff;
inline constexpr uint32_t blocks=16;
struct Options {
    bool enabled{};
    uint32_t block{}, ahead{}, vram_mib{}, experts{};
    bool tune{}, view{};
    static uint32_t setting(const char* name, uint32_t fallback, uint32_t upper) {
        const char* s=std::getenv(name);
        if (!s || !*s) return fallback;
        uint32_t n=0;
        const char* end=s+std::strlen(s);
        const auto result=std::from_chars(s,end,n);
        return result.ec==std::errc{} && result.ptr==end && n<=upper ? n : fallback;
    }
    static Options load(bool managed=false) {
        // Explicit opt-out, including malformed overrides, always takes precedence.
        if (std::getenv("EXTENSA_KV_P15") ? setting("EXTENSA_KV_P15",0,1)!=1 : !managed) return {};
        auto b=setting("EXTENSA_KV_P15_BLOCK",managed?64:128,256);
        if (b!=64 && b!=128 && b!=256) b=0;
        return {true, b, setting("EXTENSA_KV_P15_AHEAD",4,max_predictions),
                setting("EXTENSA_KV_P15_VRAM_MIB",0,65536),
                setting("EXTENSA_KV_P15_EXPERT_TARGET",0,65536),
                setting("EXTENSA_KV_P15_TUNE",managed?1:0,1)==1,
                setting("EXTENSA_KV_P15_VIEW",managed?1:0,1)==1};
    }
};

// Do not grow the existing automatic window. Account for the compact index
// chunks left resident at max_ctx as well as the hot KV slabs. Explicit page
// overrides are applied by the caller. This is a soft target, not a guarantee
// about unrelated dynamic scratch allocations.
inline uint32_t hot_cap(const Options& opt,uint32_t automatic,uint32_t total_pages,
                        uint32_t slots,uint32_t per_page,uint64_t slot_bytes,
                        uint32_t per_chunk,uint32_t chunk_slots) {
    if (!opt.enabled || (!opt.vram_mib && !opt.experts)) return automatic;
    const uint32_t floor=std::min(4u,automatic);
    for (uint32_t p=automatic;p>floor;--p) {
        const uint64_t cost=uint64_t(p)*per_page + uint64_t((total_pages-p+per_chunk-1)/per_chunk)*chunk_slots;
        if (opt.vram_mib && cost*slot_bytes > (uint64_t(opt.vram_mib)<<20)) continue;
        if (cost+opt.experts<=slots) return p;
    }
    return floor;
}

// Reference for the independent GPU reducer. Audit mode only.
inline std::vector<uint32_t> reference(const int32_t* cells,Rows rows,uint32_t last,uint32_t pages) {
    std::vector<uint64_t> seen(size_t(pages)*blocks);
    for (uint32_t r=0;r<rows.count;++r) {
        for (uint32_t i=0;i<rows.stride-rows.pad[r];++i) {
            const auto t=static_cast<uint32_t>(cells[r*rows.stride+i]);
            if (t<=last && (t>>10)<pages) seen[t>>6]|=1ull<<(t&63);
        }
    }
    std::vector<uint32_t> out(pages);
    for (uint32_t i=0;i<pages*blocks;++i) {
        if (seen[i]) out[i/blocks]|=1u<<(i%blocks);
        out[i/blocks]+=uint32_t(std::popcount(seen[i]))<<16;
    }
    return out;
}

inline uint16_t expand(uint16_t bits,uint32_t block) {
    if (!bits) return 0;
    if (!block) return full;
    if (block==64) return bits;
    const uint32_t pairs=(bits|(bits>>1))&0x5555u;
    if (block==128) return uint16_t(pairs*3);
    return uint16_t(((pairs|(pairs>>2))&0x1111u)*15);
}
struct Span {uint32_t offset{}, bytes{};};
struct Plan {
    uint16_t valid{};
    uint32_t bytes{}, count{};
    std::array<Span,12> spans{};
    void push(uint32_t offset,uint32_t size) {
        spans[count++]={offset,size};
        bytes+=size;
    }
    void copy(void* dest,const uint8_t* src) const {
        for (uint32_t i=0;i<count;++i) {
            const auto& s=spans[i];
            std::memcpy(static_cast<uint8_t*>(dest)+s.offset,src+s.offset,s.bytes);
        }
    }
    bool matches(const void* actual,const uint8_t* ref) const {
        for (uint32_t i=0;i<count;++i) {
            const auto& s=spans[i];
            if (std::memcmp(static_cast<const uint8_t*>(actual)+s.offset,ref+s.offset,s.bytes)) return false;
        }
        return true;
    }
    template<class Read>
    bool load(Read&& read,uint64_t base,uint8_t* dst) const {
        for (uint32_t i=0;i<count;++i) {
            const auto& s=spans[i];
            if (!read(base+s.offset,dst+s.offset,s.bytes)) return false;
        }
        return true;
    }
};

// All masks use 64-token units. Split by K, K-scale, V, V-scale. The pooled
// index has a separate authoritative pointer. It is never read from a partial slice.
inline Plan plan(uint16_t missing,uint32_t stride,bool split,bool tune=false) {
    Plan p{};
    if (!missing) return p;
    const unsigned runs=std::popcount(unsigned(missing)&~(unsigned(missing)<<1));
    if (!split || runs>(tune ? 5u : 3u) || std::popcount(missing)>12) {
        p.valid=full;
        p.push(0,stride);
        return p;
    }
    p.valid=missing;
    // INT8 + FP8 index only. Units are bytes per 64-token sub-block.
    for (auto plane : {Span{0,32768}, Span{524288,1024}, Span{540672,32768}, Span{1064960,1024}}) {
        // A scale plane is only 16 KiB. One contiguous span replaces
        // multiple 1 KiB reads. Only the corresponding K/V bits are valid.
        if (tune && plane.bytes==1024 && runs>1) {
            const unsigned lo=std::countr_zero(missing);
            p.push(plane.offset+plane.bytes*lo,plane.bytes*(std::bit_width(missing)-lo));
            continue;
        }
        uint32_t left=missing;
        while (left) {
            const auto lo=std::countr_zero(left);
            const auto n=std::countr_one(left>>lo);
            p.push(plane.offset+plane.bytes*lo,plane.bytes*n);
            left&=~(((1u<<n)-1u)<<lo);
        }
    }
    return p;
}

// Keep cached slices of layers due sooner. Current (unused) slices and
// slices absent from the previous pass are the first eviction candidates.
inline uint32_t keep_rank(uint32_t current,uint32_t other,bool seen,uint32_t layers) {
    return seen ? (current+layers-other)%layers : 0;
}

struct History {
    // Per layer, not adjacent calls to different QSA layers.
    std::vector<uint16_t> previous,older;
    bool seen{};
    uint32_t cursor{};
    void observe(const uint32_t* summary,uint32_t pages,const uint64_t* cold,Counters& c) {
        previous.resize(pages);
        older.resize(pages);
        uint32_t refs=0,tok=0,b64=0,b128=0,b256=0,prev=0,both=0,repeat=0,union64=0;
        for (uint32_t i=0;i<pages;++i) {
            const uint32_t v=(cold[i>>6] & (1ull<<(i&63)))?summary[i]:0;
            const uint16_t bits=static_cast<uint16_t>(v), old=previous[i];
            refs+=bits!=0;
            tok+=v>>16;
            b64+=std::popcount(bits);
            b128+=std::popcount(expand(bits,128))/2;
            b256+=std::popcount(expand(bits,256))/4;
            prev+=old!=0;
            both+=old && bits;
            repeat+=std::popcount(unsigned(old&bits));
            union64+=std::popcount(unsigned(old|bits));
            older[i]=old;
            previous[i]=bits;
        }
        ++c.decode_masks;
        c.cold_slices+=refs;
        c.unique_tokens+=tok;
        c.blocks64+=b64;
        c.blocks128+=b128;
        c.blocks256+=b256;
        if (seen) {
            c.adjacent_current+=refs;
            c.adjacent_previous+=prev;
            c.adjacent_common+=both;
            c.adjacent_union+=refs+prev-both;
            c.repeated_blocks64+=repeat;
            c.adjacent_blocks64+=union64;
        }
        seen=true;
    }
    // Prefer repeated pages, rotate through ties. skip() can remove cached
    // slices or pages no longer on disk. Neither forecast modifies QSA.
    template<class Accept>
    void predict(uint32_t limit,Accept&& accept) {
        const uint32_t n=static_cast<uint32_t>(previous.size());
        if (!n || !limit) return;
        uint32_t next=cursor;
        for (int stable=1;stable>=0;--stable) {
            for (uint32_t j=0;j<n;++j) {
                const uint32_t i=(cursor+j)%n;
                if (!previous[i] || (older[i]!=0)!=bool(stable)) continue;
                if (!accept(i,previous[i])) continue;
                next=(i+1)%n;
                if (!--limit) { cursor=next; return; }
            }
        }
        cursor=next;
    }
};
} // namespace extensa::models::qwen4_moe::kv15
