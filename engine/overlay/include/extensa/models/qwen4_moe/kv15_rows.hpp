#pragma once
// Host/device contract: one 32-bit summary per allocated page. Bits [0,16)
// are 64-token blocks, [16,32) the exact unique selected token count.
#include <cstdint>

namespace extensa::models::qwen4_moe::kv15 {
struct Rows {
    uint32_t stride{};
    uint32_t count{}; // 0 = prefill/dense/unsupported, keep original full-slice path
    uint8_t pad[16]{};
    bool valid(uint32_t cells) const {
        if (!count || count>16 || !stride || uint64_t(count)*stride!=cells) return false;
        for (uint32_t i=0; i<count; ++i) if (pad[i]>=stride) return false;
        return true;
    }
    static Rows single(uint32_t cells) { return Rows{cells,1,{}}; }
};

// Mirror qsa_tree_total_tail and the n_cells expression used by sparse CUDA
// attention. Do not count an uninitialized end of an indexer output row.
template<class Tree>
inline Rows sparse_rows(uint32_t base, uint32_t batch, uint32_t budget, uint32_t split, const Tree& tree) {
    if (batch>16 || base<budget || budget<32) return {};
    Rows r{budget,batch,{}};
    for (uint32_t i=0; i<batch; ++i) {
        const uint32_t tail = tree.has_branch() && i<tree.n_nodes ? ((base+1)&3) + tree.depth[i]
                            : split && i>=split ? ((base+1)&3) + (i-split+1)
                            : ((base+i+1)&3);
        if (tail>budget) return {};
        r.pad[i]=static_cast<uint8_t>((budget-tail)&3u);
    }
    return r;
}
} // namespace extensa::models::qwen4_moe::kv15
