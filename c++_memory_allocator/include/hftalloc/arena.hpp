#pragma once
// hft::Arena — monotonic (bump) allocator.
//
// Allocation is literally `ptr += size` plus alignment rounding. Individual
// objects can never be freed; the whole arena is released at once by reset(),
// or partially by rewinding to a saved Marker. Perfect for per-event scratch
// memory: parse a packet, build temporaries, process, reset.
//
// Destructors are NOT run on reset/rewind — that is the deal you sign with a
// monotonic allocator. create<T>() therefore requires trivially destructible
// types; anything else would silently leak resources on reset.

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

#include "pool.hpp"  // for align_up

namespace hft {

class Arena {
public:
    explicit Arena(std::size_t capacity_bytes)
        : base_(static_cast<std::byte*>(
              ::operator new(capacity_bytes, std::align_val_t(kBaseAlign)))),
          capacity_(capacity_bytes) {}

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    ~Arena() { ::operator delete(base_, std::align_val_t(kBaseAlign)); }

    // Hot path: round the cursor up to `alignment`, bump it by `bytes`.
    // Returns nullptr when the arena is exhausted (per-event scratch should be
    // sized so this never happens; callers that can't tolerate nullptr use
    // allocate()).
    void* try_allocate(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t)) {
        const std::size_t aligned = align_up(offset_, alignment);
        if (aligned + bytes > capacity_) return nullptr;
        offset_ = aligned + bytes;
        if (offset_ > high_water_) high_water_ = offset_;
        return base_ + aligned;
    }

    void* allocate(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t)) {
        void* p = try_allocate(bytes, alignment);
        if (!p) throw std::bad_alloc{};
        return p;
    }

    template <typename T, typename... Args>
    T* create(Args&&... args) {
        static_assert(std::is_trivially_destructible_v<T>,
                      "Arena never runs destructors; only trivially destructible "
                      "types may be created in it");
        return ::new (allocate(sizeof(T), alignof(T))) T(std::forward<Args>(args)...);
    }

    template <typename T>
    T* create_array(std::size_t n) {
        static_assert(std::is_trivially_destructible_v<T>,
                      "Arena never runs destructors");
        T* p = static_cast<T*>(allocate(sizeof(T) * n, alignof(T)));
        for (std::size_t i = 0; i < n; ++i) ::new (p + i) T{};
        return p;
    }

    // Release everything at once.
    void reset() noexcept { offset_ = 0; }

    // Save/restore point for nested scratch scopes.
    using Marker = std::size_t;
    Marker mark() const noexcept { return offset_; }
    void rewind(Marker m) noexcept { offset_ = m; }

    // RAII scope: everything allocated inside is released when it ends.
    class Scope {
    public:
        explicit Scope(Arena& a) : arena_(a), mark_(a.mark()) {}
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        ~Scope() { arena_.rewind(mark_); }
    private:
        Arena& arena_;
        Marker mark_;
    };

    std::size_t used()       const noexcept { return offset_; }
    std::size_t capacity()   const noexcept { return capacity_; }
    std::size_t high_water() const noexcept { return high_water_; }

private:
    static constexpr std::size_t kBaseAlign = 64;  // cache-line aligned slab

    std::byte*  base_;
    std::size_t capacity_;
    std::size_t offset_ = 0;
    std::size_t high_water_ = 0;
};

}  // namespace hft
