#pragma once
#include "kv15_plan.hpp"
#include "kv15_file.hpp"
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace extensa::models::qwen4_moe::kv15 {
// File I/O only. The worker never sees a live page table, a CUDA pointer,
// an engine stream or a mutable mapping. One job for the next layer per step.
struct Request {
    uint32_t pid{};
    int32_t disk_slot{-1};
    uint64_t offset{};
    Plan ranges{};
};
struct Job {
    uint64_t ticket{};
    uint32_t layer{}, count{};
    std::array<Request,max_predictions> requests{};
};

class Pipeline {
public:
    using Reader=std::function<bool(uint64_t,uint8_t*,uint32_t)>;
    Pipeline(uint32_t capacity,uint32_t stride,Reader reader,Counters& stats,void (*on_start)()=nullptr)
        : capacity_(std::min(max_predictions,capacity)),stride_(stride),reader_(std::move(reader)),stats_(stats) {
        for (auto& b:banks_) b.data.resize(size_t(capacity_)*stride_);
        worker_=std::thread([this,on_start]{ if(on_start) on_start(); loop(); });
        stats_.async_buffer_bytes=2ull*capacity_*stride_;
    }
    Pipeline(const Pipeline&)=delete;
    Pipeline& operator=(const Pipeline&)=delete;
    ~Pipeline() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_=true;
            for (auto& b:banks_) b.cancel=true;
        }
        signal_.notify_all();
        worker_.join();
        stats_.async_buffer_bytes=0;
    }
    // Called only on the decoding thread. Never wait for a speculative read.
    bool submit(const Job& job) {
        if (!job.count || job.count>capacity_) return false;
        std::lock_guard<std::mutex> lock(mu_);
        auto& b=banks_[job.ticket&1];
        if (b.running || b.queued) {
            ++stats_.busy_batches;
            return false;
        }
        b.job=job;
        b.cancel=false;
        b.ok=0;
        b.queued=true;
        stats_.submitted+=job.count;
        signal_.notify_one();
        return true;
    }
    // A partial batch can be used: published payloads are immutable and the
    // worker writes only to later slots. Reuse occurs after the next step.
    struct Ready {
        const Job* job{};
        const uint8_t* data{};
        uint32_t ok{},stride{};
        const Request* find(uint32_t pid,int32_t disk_slot,const uint8_t*& ptr) const {
            if (!job) return nullptr;
            for (uint32_t i=0;i<job->count;++i) {
                const auto& r=job->requests[i];
                if ((ok&(1u<<i)) && r.pid==pid && r.disk_slot==disk_slot) {
                    ptr=data+size_t(i)*stride;
                    return &r;
                }
            }
            return nullptr;
        }
    };
    Ready claim(uint64_t ticket,uint32_t layer) {
        std::lock_guard<std::mutex> lock(mu_);
        auto& b=banks_[ticket&1];
        if (b.job.ticket!=ticket || b.job.layer!=layer || b.cancel || !b.job.count) return {};
        if (b.running || b.queued) ++stats_.late_batches;
        b.cancel=true;
        b.queued=false;
        return {&b.job,b.data.data(),b.ok,stride_};
    }
    // Before a disk slot can be rewritten or recycled. No worker can still
    // be using an offset from the previous generation when this returns.
    void drain() {
        std::unique_lock<std::mutex> lock(mu_);
        for (auto& b:banks_) { b.cancel=true; b.queued=false; }
        signal_.wait(lock,[&]{return !banks_[0].running && !banks_[1].running;});
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lock(mu_);
        signal_.wait(lock,[&]{return !banks_[0].running && !banks_[0].queued &&
                                    !banks_[1].running && !banks_[1].queued;});
    }
private:
    struct Bank {
        Job job{};
        std::vector<uint8_t> data;
        bool queued{},running{},cancel{};
        uint32_t ok{};
    };
    void loop() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            signal_.wait(lock,[&]{return stopping_ || banks_[0].queued || banks_[1].queued;});
            if (stopping_) return;
            auto& b=banks_[banks_[0].queued ? 0 : 1];
            b.running=true;
            b.queued=false;
            for (uint32_t i=0;i<b.job.count && !b.cancel;++i) {
                const auto& r=b.job.requests[i];
                auto* dst=b.data.data()+size_t(i)*stride_;
                lock.unlock();
                bool ok=false;
                try {
                    ok=r.ranges.load([&](uint64_t offset,uint8_t* p,uint32_t size){
                        if (!reader_(offset,p,size)) return false;
                        stats_.background_bytes+=size;
                        return true;
                    },r.offset,dst);
                } catch (...) {
                    // Speculation is optional. No bytes from a failed slice are published.
                }
                lock.lock();
                if (ok && !b.cancel) { b.ok|=1u<<i; ++stats_.ready_pages; }
                if (!ok) ++stats_.prefetch_errors;
            }
            b.running=false;
            signal_.notify_all();
        }
    }
    uint32_t capacity_,stride_;
    Reader reader_;
    Counters& stats_;
    Bank banks_[2];
    std::mutex mu_;
    std::condition_variable signal_;
    bool stopping_{};
    std::thread worker_;
};

// An incomplete hit in the staging cache must remain pinned. Preserve only
// bytes from a verified slot identity, then fill the exact missing union.
struct Coverage {
    uint16_t valid{};
    bool whole{}; // includes pooled index bytes as stored in the layer
    bool covers(uint16_t needed,bool split) const {
        return whole || (split && (valid&needed)==needed);
    }
};
template<class Read>
bool fill(uint8_t* dst,Coverage& coverage,uint16_t needed,bool split,uint32_t stride,
          uint64_t offset,const Request* prediction,const uint8_t* data,Counters& stats,Read&& read,bool tune=false) {
    if (coverage.covers(needed,split)) return true;
    uint16_t missing=split?uint16_t(needed&~coverage.valid):full;
    if (prediction && prediction->offset==offset && (prediction->ranges.valid&missing) &&
        (split || prediction->ranges.valid==full) &&
        (!tune || plan(uint16_t(missing&~prediction->ranges.valid),stride,split,true).bytes!=stride)) {
        const auto& p=prediction->ranges;
        p.copy(dst,data);
        coverage.valid|=p.valid;
        coverage.whole=p.bytes==stride;
        ++stats.consumed_pages;
        stats.used_bytes+=p.bytes;
        missing&=~p.valid;
    }
    if (!missing) return true;
    const auto r=plan(missing,stride,split,tune);
    if (!r.load([&](uint64_t off,uint8_t* ptr,uint32_t n) {
        if (!read(off,ptr,n)) return false;
        ++stats.foreground_ops;
        stats.foreground_bytes+=n;
        return true;
    },offset,dst)) return false;
    if (r.bytes==stride) {
        ++stats.whole_reads;
        coverage.whole=true;
        if (split && missing!=full) stats.fallback_bytes+=stride;
    } else {
        ++stats.partial_reads;
    }
    coverage.valid|=r.valid;
    return true;
}

inline bool audit(const uint8_t* ptr,const uint8_t* reference,Coverage coverage,
                  uint16_t needed,bool split,uint32_t stride) {
    if (!coverage.covers(needed,split)) return false;
    if (coverage.whole) return !std::memcmp(ptr,reference,stride);
    // A fragmented union may be the result of several earlier loads. Never
    // validate the holes or a separate index against stale bytes in a slot.
    for (unsigned b=0;b<16;++b) if (coverage.valid&(1u<<b))
        if (!plan(uint16_t(1u<<b),stride,true).matches(ptr,reference)) return false;
    return true;
}

// The decode thread owns the history and page masks. Only the private
// two-bank pipeline can read immutable file offsets in the background.
struct State {
    explicit State(Options options):opt(options) {}
    Options opt;
    std::array<History,10> history;
    std::unique_ptr<Pipeline> pipe;
#ifdef _WIN32
    SpillView view;
    uint64_t check_view{};
#endif
    uint32_t* gpu{}, *host{};
    uint64_t step{},retry_us{},next_memory_check{};
    Job forecast{};
    void reset() {
        pipe.reset();
#ifdef _WIN32
        view.reset();
        check_view=0;
#endif
        forecast={};
        step=retry_us=next_memory_check=0;
        for (auto& h:history) h=History{};
    }
};
} // namespace extensa::models::qwen4_moe::kv15
