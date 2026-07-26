#pragma once
// STL integration, two ways:
//
// 1. hft::PoolResource — a std::pmr::memory_resource (the modern C++17
//    polymorphic-allocator interface) backed by size-class pools. Plug it into
//    any std::pmr container: std::pmr::list<T> l{&resource};
//
// 2. hft::PoolAllocator<T> — a classic Allocator-requirements adapter over the
//    same resource, so pre-pmr container types work too:
//    std::vector<Order, hft::PoolAllocator<Order>> v{alloc};
//
// The size-class design exists because STL containers don't request the type
// you named: std::map<K,V> REBINDS the allocator to its internal red-black
// tree node type (std::_Rb_tree_node<pair<const K,V>> in libstdc++) and
// allocates those. A fixed-size pool for `pair<K,V>` would be useless — the
// resource must serve whatever size shows up. Per-class hit counters are kept
// so you can watch the rebind happen (see stats()).

#include <array>
#include <cstddef>
#include <memory_resource>
#include <new>

#include "pool.hpp"

namespace hft {

class PoolResource : public std::pmr::memory_resource {
public:
    explicit PoolResource(std::size_t blocks_per_slab = 1024)
        : p16_(blocks_per_slab, Exhaustion::Grow),
          p32_(blocks_per_slab, Exhaustion::Grow),
          p64_(blocks_per_slab, Exhaustion::Grow),
          p128_(blocks_per_slab, Exhaustion::Grow),
          p256_(blocks_per_slab, Exhaustion::Grow),
          p512_(blocks_per_slab, Exhaustion::Grow) {}

    struct Stats {
        // Allocation counts per size class {16,32,64,128,256,512} and for
        // requests that fell through to ::operator new.
        std::array<std::size_t, 6> class_hits{};
        std::size_t upstream_hits = 0;
    };
    const Stats& stats() const noexcept { return stats_; }

private:
    // All size classes are powers of two >= 16, so any request with
    // align <= 16 (== alignof(std::max_align_t) on x86-64) is satisfiable.
    // Bigger alignments and requests over 512 bytes go upstream.
    static constexpr std::size_t kMaxAlign = 16;
    static constexpr std::size_t kMaxBlock = 512;

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        if (alignment <= kMaxAlign && bytes <= kMaxBlock) {
            if (bytes <= 16)  { ++stats_.class_hits[0]; return p16_.allocate(); }
            if (bytes <= 32)  { ++stats_.class_hits[1]; return p32_.allocate(); }
            if (bytes <= 64)  { ++stats_.class_hits[2]; return p64_.allocate(); }
            if (bytes <= 128) { ++stats_.class_hits[3]; return p128_.allocate(); }
            if (bytes <= 256) { ++stats_.class_hits[4]; return p256_.allocate(); }
            ++stats_.class_hits[5];
            return p512_.allocate();
        }
        ++stats_.upstream_hits;
        return ::operator new(bytes, std::align_val_t(alignment));
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        if (alignment <= kMaxAlign && bytes <= kMaxBlock) {
            if (bytes <= 16)  { p16_.deallocate(p);  return; }
            if (bytes <= 32)  { p32_.deallocate(p);  return; }
            if (bytes <= 64)  { p64_.deallocate(p);  return; }
            if (bytes <= 128) { p128_.deallocate(p); return; }
            if (bytes <= 256) { p256_.deallocate(p); return; }
            p512_.deallocate(p);
            return;
        }
        ::operator delete(p, std::align_val_t(alignment));
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }

    Pool<16, 16>  p16_;
    Pool<32, 16>  p32_;
    Pool<64, 16>  p64_;
    Pool<128, 16> p128_;
    Pool<256, 16> p256_;
    Pool<512, 16> p512_;
    Stats stats_;
};

// Classic Allocator-requirements adapter. The container copy-constructs this
// under a rebound type (PoolAllocator<Node>) via the converting constructor —
// that is the "rebind" machinery in action.
template <typename T>
class PoolAllocator {
public:
    using value_type = T;

    // Stateful allocators must not propagate a dangling resource; keep the
    // container and the resource lifetimes tied together at the call site.
    explicit PoolAllocator(PoolResource* r) noexcept : resource_(r) {}

    template <typename U>
    PoolAllocator(const PoolAllocator<U>& other) noexcept : resource_(other.resource_) {}

    T* allocate(std::size_t n) {
        return static_cast<T*>(resource_->allocate(n * sizeof(T), alignof(T)));
    }

    void deallocate(T* p, std::size_t n) noexcept {
        resource_->deallocate(p, n * sizeof(T), alignof(T));
    }

    // Two allocators are interchangeable iff they draw from the same resource;
    // containers use this to decide whether storage can be handed over on
    // move/swap.
    template <typename U>
    bool operator==(const PoolAllocator<U>& other) const noexcept {
        return resource_ == other.resource_;
    }
    template <typename U>
    bool operator!=(const PoolAllocator<U>& other) const noexcept {
        return !(*this == other);
    }

    PoolResource* resource() const noexcept { return resource_; }

private:
    template <typename U> friend class PoolAllocator;
    PoolResource* resource_;
};

}  // namespace hft
