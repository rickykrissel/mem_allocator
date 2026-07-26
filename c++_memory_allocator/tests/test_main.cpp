// Correctness tests for hftalloc. Build with -DHFT_DEBUG so the
// instrumentation paths (canaries, poisoning, double-free, leak check) are
// compiled in and testable.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <memory_resource>
#include <string>
#include <vector>

#include "hftalloc/arena.hpp"
#include "hftalloc/pool.hpp"
#include "hftalloc/stl_adapter.hpp"

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        ++g_checks;                                                        \
        if (!(cond)) {                                                     \
            ++g_failures;                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                  \
    } while (0)

#ifdef HFT_DEBUG
// Capture debug violations instead of aborting so we can assert on them.
static std::string g_last_violation;
static void capture_handler(const char* what, void*) { g_last_violation = what; }
struct HandlerGuard {
    HandlerGuard() { g_last_violation.clear(); hft::set_debug_handler(&capture_handler); }
    ~HandlerGuard() { hft::set_debug_handler(&hft::detail::default_debug_handler); }
};
static bool violation_contains(const char* needle) {
    return g_last_violation.find(needle) != std::string::npos;
}
#endif

// ---------------------------------------------------------------- pool basics

static void test_pool_alloc_free_reuse() {
    hft::Pool<64> pool(8);
    void* a = pool.allocate();
    void* b = pool.allocate();
    CHECK(a != nullptr && b != nullptr && a != b);
    pool.deallocate(b);
    // LIFO reuse: the most recently freed block comes back first (hot in cache).
    void* c = pool.allocate();
    CHECK(c == b);
    pool.deallocate(a);
    pool.deallocate(c);
    CHECK(pool.live() == 0);
    CHECK(pool.allocs() == 3 && pool.frees() == 3);
    CHECK(pool.high_water() == 2);
}

static void test_pool_alignment() {
    hft::Pool<24, 32> pool(16);
    std::vector<void*> ptrs;
    for (int i = 0; i < 16; ++i) {
        void* p = pool.allocate();
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 32 == 0);
        ptrs.push_back(p);
    }
    for (void* p : ptrs) pool.deallocate(p);
}

static void test_pool_exhaustion_fail() {
    hft::Pool<64> pool(4, hft::Exhaustion::Fail);
    void* ptrs[4];
    for (auto& p : ptrs) p = pool.allocate();
    CHECK(pool.try_allocate() == nullptr);
    bool threw = false;
    try { pool.allocate(); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw);
    for (auto* p : ptrs) pool.deallocate(p);
    void* again = pool.try_allocate();
    CHECK(again != nullptr);
    pool.deallocate(again);
}

static void test_pool_grow() {
    hft::Pool<64> pool(4, hft::Exhaustion::Grow);
    std::vector<void*> ptrs;
    for (int i = 0; i < 20; ++i) ptrs.push_back(pool.allocate());
    CHECK(pool.capacity() >= 20);
    for (void* p : ptrs) pool.deallocate(p);
}

static void test_fresh_pool_contiguous() {
    // A fresh pool hands out ascending contiguous addresses — the property the
    // locality benchmark leans on.
    hft::Pool<64, 16> pool(64);
    std::vector<std::byte*> ptrs;
    for (int i = 0; i < 64; ++i)
        ptrs.push_back(static_cast<std::byte*>(pool.allocate()));
    bool contiguous = true;
    for (int i = 1; i < 64; ++i)
        if (ptrs[i] - ptrs[i - 1] != static_cast<std::ptrdiff_t>(pool.stride()))
            contiguous = false;
    CHECK(contiguous);
    for (auto* p : ptrs) pool.deallocate(p);
}

// ------------------------------------------------------------- object pool

struct Probe {
    static int live;
    int value;
    explicit Probe(int v) : value(v) { ++live; }
    ~Probe() { --live; }
};
int Probe::live = 0;

static void test_object_pool_ctor_dtor() {
    hft::ObjectPool<Probe> pool(8);
    Probe* p = pool.create(42);
    CHECK(Probe::live == 1);
    CHECK(p->value == 42);
    pool.destroy(p);
    CHECK(Probe::live == 0);
}

// ------------------------------------------------------------------- arena

static void test_arena_bump_and_alignment() {
    hft::Arena arena(4096);
    void* a = arena.allocate(10, 8);
    void* b = arena.allocate(10, 64);
    CHECK(reinterpret_cast<std::uintptr_t>(a) % 8 == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(b) % 64 == 0);
    CHECK(arena.used() >= 20);
}

static void test_arena_reset_and_scope() {
    hft::Arena arena(4096);
    arena.allocate(100);
    const auto before = arena.used();
    {
        hft::Arena::Scope scope(arena);
        arena.allocate(1000);
        CHECK(arena.used() > before);
    }
    CHECK(arena.used() == before);
    arena.reset();
    CHECK(arena.used() == 0);
    // Sequential int allocations are tightly packed.
    auto* x = arena.create<int>(1);
    auto* y = arena.create<int>(2);
    CHECK(reinterpret_cast<std::byte*>(y) - reinterpret_cast<std::byte*>(x) ==
          sizeof(int));
    CHECK(*x == 1 && *y == 2);
}

static void test_arena_exhaustion() {
    hft::Arena arena(64);
    CHECK(arena.try_allocate(32, 8) != nullptr);
    CHECK(arena.try_allocate(64, 8) == nullptr);
    bool threw = false;
    try { arena.allocate(64, 8); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw);
}

// -------------------------------------------------------------- STL adapter

static void test_stl_vector_and_list() {
    hft::PoolResource res(256);
    hft::PoolAllocator<int> alloc(&res);

    std::vector<int, hft::PoolAllocator<int>> v(alloc);
    for (int i = 0; i < 100; ++i) v.push_back(i);
    CHECK(v.size() == 100 && v[99] == 99);

    std::list<int, hft::PoolAllocator<int>> l(alloc);
    for (int i = 0; i < 100; ++i) l.push_back(i);
    CHECK(l.size() == 100 && l.back() == 99);
}

static void test_stl_map_rebind() {
    hft::PoolResource res(256);
    using Alloc = hft::PoolAllocator<std::pair<const int, int>>;
    std::map<int, int, std::less<int>, Alloc> m{Alloc(&res)};
    for (int i = 0; i < 50; ++i) m[i] = i * i;
    CHECK(m.size() == 50 && m[7] == 49);

    // The map never allocated pair<const int,int> — it rebound the allocator
    // to its red-black tree node type. Node allocations must have landed in
    // one of the size classes (nodes are ~48 bytes in libstdc++), not upstream.
    const auto& st = res.stats();
    std::size_t class_total = 0;
    for (auto h : st.class_hits) class_total += h;
    CHECK(class_total >= 50);
    CHECK(st.upstream_hits == 0);
}

static void test_pmr_container() {
    hft::PoolResource res(256);
    std::pmr::list<int> l(&res);
    for (int i = 0; i < 100; ++i) l.push_back(i);
    CHECK(l.size() == 100);
    std::pmr::map<int, int> m(&res);
    for (int i = 0; i < 50; ++i) m[i] = i;
    CHECK(m.size() == 50);
}

static void test_resource_large_goes_upstream() {
    hft::PoolResource res(64);
    void* big = res.allocate(4096, 16);
    CHECK(big != nullptr);
    CHECK(res.stats().upstream_hits == 1);
    res.deallocate(big, 4096, 16);
}

// ---------------------------------------------------- debug instrumentation

#ifdef HFT_DEBUG

static void test_double_free_detected() {
    HandlerGuard guard;
    hft::Pool<64> pool(8);
    void* p = pool.allocate();
    pool.deallocate(p);
    CHECK(g_last_violation.empty());
    pool.deallocate(p);
    CHECK(violation_contains("double free"));
}

static void test_foreign_pointer_detected() {
    HandlerGuard guard;
    hft::Pool<64> pool(8);
    int on_stack = 0;
    pool.deallocate(&on_stack);
    CHECK(violation_contains("not owned"));
}

static void test_canary_overrun_detected() {
    HandlerGuard guard;
    hft::Pool<64> pool(8);
    auto* p = static_cast<std::byte*>(pool.allocate());
    std::memset(p, 0xAB, 64 + 4);  // write 4 bytes past the block
    pool.deallocate(p);
    CHECK(violation_contains("canary"));
}

static void test_use_after_free_write_detected() {
    HandlerGuard guard;
    hft::Pool<64> pool(1);  // single block: next allocate returns this block
    auto* p = static_cast<std::byte*>(pool.allocate());
    pool.deallocate(p);
    p[32] = std::byte{0x00};  // dirty the freed block past the free-list link
    void* q = pool.allocate();
    CHECK(violation_contains("use-after-free"));
    pool.deallocate(q);
}

static void test_leak_detected_at_destruction() {
    HandlerGuard guard;
    {
        hft::Pool<64> pool(8);
        (void)pool.allocate();  // never freed
    }
    CHECK(violation_contains("leak"));
}

static void test_poison_pattern_present() {
    HandlerGuard guard;
    hft::Pool<64> pool(1);
    auto* p = static_cast<std::byte*>(pool.allocate());
    pool.deallocate(p);
    // Bytes past the free-list link must carry 0xDEADBEEF (little-endian:
    // EF BE AD DE repeating). Offset 8 is a 4-byte-aligned pattern boundary.
    CHECK(p[8] == std::byte{0xEF} && p[9] == std::byte{0xBE} &&
          p[10] == std::byte{0xAD} && p[11] == std::byte{0xDE});
    void* q = pool.allocate();
    pool.deallocate(q);
}

#endif  // HFT_DEBUG

int main() {
    test_pool_alloc_free_reuse();
    test_pool_alignment();
    test_pool_exhaustion_fail();
    test_pool_grow();
    test_fresh_pool_contiguous();
    test_object_pool_ctor_dtor();
    test_arena_bump_and_alignment();
    test_arena_reset_and_scope();
    test_arena_exhaustion();
    test_stl_vector_and_list();
    test_stl_map_rebind();
    test_pmr_container();
    test_resource_large_goes_upstream();
#ifdef HFT_DEBUG
    test_double_free_detected();
    test_foreign_pointer_detected();
    test_canary_overrun_detected();
    test_use_after_free_write_detected();
    test_leak_detected_at_destruction();
    test_poison_pattern_present();
#endif
    std::printf("%d checks, %d failure(s)\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
