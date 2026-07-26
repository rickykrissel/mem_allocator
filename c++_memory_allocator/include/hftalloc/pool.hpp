#pragma once
// hft::Pool — fixed-size block pool allocator with an intrusive free list.
//
// Allocation pops the head of the free list; deallocation pushes the block
// back. Both are O(1): two pointer writes, no search, no coalescing, no
// syscalls. The "next" pointer of the free list is stored inside the free
// block itself — unused memory is free real estate.
//
// Compile with -DHFT_DEBUG to enable instrumentation:
//   * front/back canary words per block (overrun detection, checked on
//     both allocate and deallocate)
//   * freed blocks poisoned with 0xDEADBEEF (use-after-free writes are
//     detected when the block is next handed out)
//   * per-block state byte in a sidecar array (O(1) double-free and
//     invalid-pointer detection — no free-list scan)
//   * leak check at pool destruction (allocs minus frees must be zero)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

namespace hft {

constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// Slab exhaustion policy. Trading systems pre-size everything at startup and
// treat exhaustion as a bug (no allocation on the hot path, ever) — that is
// Fail. Grow chains another slab, which is convenient for general use but
// means a possible ::operator new on the hot path.
enum class Exhaustion { Fail, Grow };

#ifdef HFT_DEBUG
// Debug violations route through a replaceable handler so tests can observe
// them; the default prints and aborts.
using DebugHandler = void (*)(const char* what, void* ptr);
namespace detail {
inline void default_debug_handler(const char* what, void* ptr) {
    std::fprintf(stderr, "[hftalloc] %s (ptr=%p)\n", what, ptr);
    std::abort();
}
inline DebugHandler& debug_handler_ref() {
    static DebugHandler h = &default_debug_handler;
    return h;
}
}  // namespace detail
inline void set_debug_handler(DebugHandler h) { detail::debug_handler_ref() = h; }
inline void debug_fail(const char* what, void* ptr) { detail::debug_handler_ref()(what, ptr); }
#endif

template <std::size_t BlockSize, std::size_t Alignment = alignof(std::max_align_t)>
class Pool {
    static_assert(BlockSize > 0, "BlockSize must be nonzero");
    static_assert((Alignment & (Alignment - 1)) == 0, "Alignment must be a power of two");

    struct FreeNode { FreeNode* next; };

    // The free-list node lives inside the unused block, so every block must be
    // big enough for a pointer and aligned for one.
    static constexpr std::size_t kAlign =
        Alignment > alignof(FreeNode) ? Alignment : alignof(FreeNode);
    static constexpr std::size_t kPayload =
        align_up(BlockSize < sizeof(FreeNode) ? sizeof(FreeNode) : BlockSize, kAlign);

#ifdef HFT_DEBUG
    static constexpr std::uint64_t kFrontCanary = 0xCAFEBABEDEADC0DEull;
    static constexpr std::uint64_t kBackCanary  = 0xF00DFACEBAADF00Dull;
    static constexpr std::uint32_t kPoison      = 0xDEADBEEFu;
    // Front canary occupies a full alignment quantum so the user region keeps
    // its alignment; back canary is 8 raw bytes, then the stride re-aligns.
    static constexpr std::size_t kUserOff = align_up(sizeof(std::uint64_t), kAlign);
    static constexpr std::size_t kStride =
        align_up(kUserOff + kPayload + sizeof(std::uint64_t), kAlign);
    enum : std::uint8_t { kStateFree = 0, kStateLive = 1 };
#else
    static constexpr std::size_t kUserOff = 0;
    static constexpr std::size_t kStride  = kPayload;
#endif

    struct Slab {
        std::byte*   mem;
        std::size_t  nblocks;
        Slab*        next;
#ifdef HFT_DEBUG
        std::uint8_t* state;  // one byte per block: kStateFree / kStateLive
#endif
    };

public:
    explicit Pool(std::size_t blocks_per_slab, Exhaustion policy = Exhaustion::Fail)
        : blocks_per_slab_(blocks_per_slab ? blocks_per_slab : 1), policy_(policy) {
        add_slab();
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    ~Pool() {
#ifdef HFT_DEBUG
        if (live_ != 0) {
            char msg[96];
            std::snprintf(msg, sizeof msg, "leak: %llu block(s) still live at pool destruction",
                          static_cast<unsigned long long>(live_));
            debug_fail(msg, nullptr);
        }
#endif
        for (Slab* s = slabs_; s;) {
            Slab* nx = s->next;
            ::operator delete(s->mem, std::align_val_t(kAlign));
#ifdef HFT_DEBUG
            delete[] s->state;
#endif
            delete s;
            s = nx;
        }
    }

    // Hot path: pop the free-list head. Throws std::bad_alloc on exhaustion
    // under Exhaustion::Fail; grows under Exhaustion::Grow.
    void* allocate() {
        void* p = try_allocate();
        if (!p) throw std::bad_alloc{};
        return p;
    }

    // Like allocate() but returns nullptr on exhaustion under Fail.
    void* try_allocate() {
        if (!free_head_) {
            if (policy_ == Exhaustion::Fail) return nullptr;
            add_slab();
        }
        FreeNode* node = free_head_;
        free_head_ = node->next;
        void* user = node;
#ifdef HFT_DEBUG
        debug_on_allocate(user);
#endif
        ++allocs_;
        ++live_;
        if (live_ > high_water_) high_water_ = live_;
        return user;
    }

    // Hot path: push the block back on the free list.
    void deallocate(void* p) {
        if (!p) return;
#ifdef HFT_DEBUG
        if (!debug_on_deallocate(p)) return;  // violation reported; keep state sane
#endif
        // Placement-new the free-list node into the storage. This starts the
        // lifetime of a FreeNode object there, so reading node->next later in
        // try_allocate() is well-defined (no strict-aliasing games).
        FreeNode* node = ::new (p) FreeNode{free_head_};
        free_head_ = node;
        ++frees_;
        --live_;
    }

    // Introspection (cheap enough to keep in release builds).
    std::size_t live()       const noexcept { return live_; }
    std::size_t high_water() const noexcept { return high_water_; }
    std::size_t allocs()     const noexcept { return allocs_; }
    std::size_t frees()      const noexcept { return frees_; }
    std::size_t capacity()   const noexcept { return capacity_; }
    static constexpr std::size_t block_size() noexcept { return BlockSize; }
    static constexpr std::size_t stride()     noexcept { return kStride; }

private:
    void add_slab() {
        auto* mem = static_cast<std::byte*>(
            ::operator new(blocks_per_slab_ * kStride, std::align_val_t(kAlign)));
        Slab* s = new Slab{mem, blocks_per_slab_, slabs_
#ifdef HFT_DEBUG
                           , nullptr
#endif
        };
#ifdef HFT_DEBUG
        s->state = new std::uint8_t[blocks_per_slab_]();
#endif
        slabs_ = s;
        capacity_ += blocks_per_slab_;

        // Carve the slab into blocks and thread them onto the free list in
        // address order (so a fresh pool hands out contiguous, ascending
        // addresses — this is where the cache-locality win comes from).
        for (std::size_t i = blocks_per_slab_; i-- > 0;) {
            std::byte* block = mem + i * kStride;
            void* user = block + kUserOff;
#ifdef HFT_DEBUG
            write_canaries(block);
            poison(user);
#endif
            FreeNode* node = ::new (user) FreeNode{free_head_};
            free_head_ = node;
        }
    }

#ifdef HFT_DEBUG
    // Canaries are read/written with memcpy: the bytes never hold a live
    // uint64_t object, and memcpy sidesteps strict-aliasing entirely.
    static void write_canaries(std::byte* block) {
        std::memcpy(block, &kFrontCanary, sizeof kFrontCanary);
        std::memcpy(block + kUserOff + kPayload, &kBackCanary, sizeof kBackCanary);
    }
    static bool check_canaries(std::byte* block) {
        std::uint64_t f, b;
        std::memcpy(&f, block, sizeof f);
        std::memcpy(&b, block + kUserOff + kPayload, sizeof b);
        return f == kFrontCanary && b == kBackCanary;
    }
    static void poison(void* user) {
        auto* p = static_cast<std::byte*>(user);
        for (std::size_t i = 0; i < kPayload; i += sizeof kPoison)
            std::memcpy(p + i, &kPoison, sizeof kPoison);
    }
    // The first sizeof(FreeNode) bytes hold the free-list link; everything
    // after it must still carry the poison pattern.
    static bool poison_intact(const void* user) {
        auto* p = static_cast<const std::byte*>(user);
        for (std::size_t i = sizeof(FreeNode); i < kPayload; ++i) {
            const auto expect =
                static_cast<std::byte>(kPoison >> (8 * (i % sizeof kPoison)));
            if (p[i] != expect) return false;
        }
        return true;
    }

    // Map a user pointer back to (slab, block index); nullptr slab = foreign.
    Slab* find_block(void* p, std::size_t& index) const {
        auto* b = static_cast<std::byte*>(p);
        for (Slab* s = slabs_; s; s = s->next) {
            std::byte* lo = s->mem + kUserOff;
            std::byte* hi = s->mem + s->nblocks * kStride;
            if (b >= lo && b < hi) {
                const std::size_t off = static_cast<std::size_t>(b - lo);
                if (off % kStride != 0) return nullptr;  // misaligned interior pointer
                index = off / kStride;
                return s;
            }
        }
        return nullptr;
    }

    void debug_on_allocate(void* user) {
        std::size_t idx = 0;
        Slab* s = find_block(user, idx);
        std::byte* block = static_cast<std::byte*>(user) - kUserOff;
        if (!check_canaries(block)) debug_fail("canary smashed (detected on allocate)", user);
        if (!poison_intact(user)) debug_fail("use-after-free write detected", user);
        if (s) s->state[idx] = kStateLive;
    }

    bool debug_on_deallocate(void* p) {
        std::size_t idx = 0;
        Slab* s = find_block(p, idx);
        if (!s) {
            debug_fail("deallocate of pointer not owned by this pool", p);
            return false;
        }
        if (s->state[idx] == kStateFree) {
            debug_fail("double free", p);
            return false;
        }
        std::byte* block = static_cast<std::byte*>(p) - kUserOff;
        if (!check_canaries(block)) {
            debug_fail("canary smashed (buffer overrun)", p);
            write_canaries(block);  // repair so the block stays usable
        }
        s->state[idx] = kStateFree;
        poison(p);
        return true;
    }
#endif

    FreeNode*   free_head_ = nullptr;
    Slab*       slabs_ = nullptr;
    std::size_t blocks_per_slab_;
    Exhaustion  policy_;
    std::size_t capacity_ = 0;
    std::size_t live_ = 0;
    std::size_t high_water_ = 0;
    std::size_t allocs_ = 0;
    std::size_t frees_ = 0;
};

// Typed convenience wrapper: construct/destroy T objects in pool storage.
// create() is placement new; destroy() is an explicit destructor call — the
// pool hands out raw storage, object lifetimes are managed here.
template <typename T>
class ObjectPool {
public:
    explicit ObjectPool(std::size_t blocks_per_slab, Exhaustion policy = Exhaustion::Fail)
        : pool_(blocks_per_slab, policy) {}

    template <typename... Args>
    T* create(Args&&... args) {
        void* p = pool_.allocate();
        try {
            return ::new (p) T(std::forward<Args>(args)...);
        } catch (...) {
            pool_.deallocate(p);
            throw;
        }
    }

    void destroy(T* obj) {
        if (!obj) return;
        obj->~T();
        pool_.deallocate(obj);
    }

    Pool<sizeof(T), alignof(T)>&       raw()       noexcept { return pool_; }
    const Pool<sizeof(T), alignof(T)>& raw() const noexcept { return pool_; }

private:
    Pool<sizeof(T), alignof(T)> pool_;
};

}  // namespace hft
