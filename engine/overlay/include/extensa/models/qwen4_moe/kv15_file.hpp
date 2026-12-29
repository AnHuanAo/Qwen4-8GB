#pragma once
#ifdef _WIN32
#include "extensa/core/win_compat.hpp"
#include <cstdint>
#include <cstring>
namespace extensa::models::qwen4_moe::kv15 {
// OVERLAPPED offsets on a synchronous HANDLE do not permit concurrent reads.
// Use an independent manual-reset event per issuing thread. The caller always
// waits on its own event, never on the shared file handle. No IOCP/APC.
inline bool positioned(HANDLE file,bool async,bool write,uint64_t offset,void* data,
                       DWORD size,DWORD& transferred) {
    struct Event {
        HANDLE h=::CreateEventW(nullptr,TRUE,FALSE,nullptr);
        ~Event(){ if (h) ::CloseHandle(h); }
    };
    OVERLAPPED ov{};
    ov.Offset=static_cast<DWORD>(offset);
    ov.OffsetHigh=static_cast<DWORD>(offset>>32);
    if (async) {
        thread_local Event event;
        if (!event.h) { ::SetLastError(ERROR_NOT_ENOUGH_MEMORY); return false; }
        ov.hEvent=event.h;
        if (!::ResetEvent(ov.hEvent)) return false;
    }
    const BOOL issued=write ? ::WriteFile(file,data,size,&transferred,&ov)
                            : ::ReadFile(file,data,size,&transferred,&ov);
    if (issued) return true;
    if (!async || ::GetLastError()!=ERROR_IO_PENDING) return false;
    return ::GetOverlappedResult(file,&ov,&transferred,TRUE)!=FALSE;
}
// File-backed, read-only view of the spill file. The decoding thread is
// the sole reader of this view. The worker and audit always use ReadFile.
// Never keep a view across writes, file close, or a change of generation.
class SpillView {
    const uint8_t* ptr_{};
    uint64_t size_{};
public:
    SpillView()=default;
    SpillView(const SpillView&)=delete;
    SpillView& operator=(const SpillView&)=delete;
    ~SpillView() { reset(); }
    void reset() {
        if (ptr_) ::UnmapViewOfFile(ptr_);
        ptr_=nullptr;
        size_=0;
    }
    bool attach(HANDLE file,uint64_t limit,bool* deferred=nullptr) {
        reset();
        if (deferred) *deferred=false;
        LARGE_INTEGER n{};
        if (!::GetFileSizeEx(file,&n) || n.QuadPart<=0) return false;
        if (uint64_t(n.QuadPart)>limit) {
            if (deferred) *deferred=true;
            return false;
        }
        HANDLE map=::CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
        if (!map) return false;
        ptr_=static_cast<const uint8_t*>(::MapViewOfFile(map,FILE_MAP_READ,0,0,0));
        ::CloseHandle(map);
        if (ptr_) size_=uint64_t(n.QuadPart);
        return ptr_!=nullptr;
    }
    uint64_t size() const { return size_; }
    bool read(uint64_t offset,uint8_t* dst,uint32_t n) const {
        if (!ptr_ || offset>size_ || n>size_-offset) return false;
#ifdef _MSC_VER
        __try {
            std::memcpy(dst,ptr_+offset,n);
        } __except (GetExceptionCode()==EXCEPTION_IN_PAGE_ERROR ?
                    EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            // A media fault must retry the exact range via the ordinary path.
            return false;
        }
#else
        std::memcpy(dst,ptr_+offset,n);
#endif
        return true;
    }
};

inline void lower_priority() {
    (void)::SetThreadPriority(::GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
}
}
#else
namespace extensa::models::qwen4_moe::kv15 { inline void lower_priority() {} }
#endif
