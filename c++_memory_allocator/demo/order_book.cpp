// Integration demo: a small limit order book whose Order objects come either
// from hft::ObjectPool (pool mode) or new/delete (heap mode). Same book, same
// deterministic workload, per-op latency percentiles for both — this shows
// the allocator mattering in context, not in isolation.
//
// Book structure: fixed price grid, one intrusive doubly-linked FIFO queue of
// orders per price level, order-id -> pointer table for O(1) cancels. Orders
// are 64 bytes (one cache line).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <x86intrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "hftalloc/pool.hpp"

static inline std::uint64_t rdtsc() { return __rdtsc(); }
static double g_ns_per_cycle = 0.0;

static void calibrate() {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const std::uint64_t c0 = rdtsc();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - t0).count() < 200) {}
    const std::uint64_t c1 = rdtsc();
    const auto t1 = clock::now();
    g_ns_per_cycle = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
        static_cast<double>(c1 - c0);
}

struct Order {
    std::uint64_t id;
    Order* prev;
    Order* next;
    std::int32_t price;   // tick index into the grid
    std::int32_t qty;
    std::int32_t side;    // 0 = bid, 1 = ask
    char pad[28];         // pad to one cache line
};
static_assert(sizeof(Order) == 64);

constexpr std::int32_t kPriceLevels = 8192;
constexpr std::size_t kMaxLive = 1 << 16;
constexpr std::size_t kMaxOrderId = 1'100'000;  // ids are sequential; direct-index table

struct Level {
    Order* head = nullptr;
    Order* tail = nullptr;
};

// Allocator policies for the book template.
struct HeapPolicy {
    static constexpr const char* name = "new/delete";
    Order* create() { return new Order{}; }
    void destroy(Order* o) { delete o; }
};
struct PoolPolicy {
    static constexpr const char* name = "hft::ObjectPool";
    // Pre-sized at startup, Exhaustion::Fail: no allocation on the hot path,
    // ever. Running out is a bug, not a condition to handle.
    hft::ObjectPool<Order> pool{kMaxLive};
    Order* create() { return pool.create(); }
    void destroy(Order* o) { pool.destroy(o); }
};

template <typename AllocPolicy>
class OrderBook {
public:
    OrderBook() : levels_(2 * kPriceLevels), by_id_(kMaxOrderId, nullptr) {}

    ~OrderBook() {
        for (Order*& o : by_id_)
            if (o) { alloc_.destroy(o); o = nullptr; }
    }

    void add(std::uint64_t id, std::int32_t price, std::int32_t qty, std::int32_t side) {
        Order* o = alloc_.create();
        o->id = id; o->price = price; o->qty = qty; o->side = side;
        o->next = nullptr;
        Level& lvl = level(side, price);
        o->prev = lvl.tail;
        if (lvl.tail) lvl.tail->next = o; else lvl.head = o;
        lvl.tail = o;
        by_id_[id] = o;
    }

    void cancel(std::uint64_t id) {
        Order*& slot = by_id_[id];
        Order* o = slot;
        if (!o) return;
        Level& lvl = level(o->side, o->price);
        if (o->prev) o->prev->next = o->next; else lvl.head = o->next;
        if (o->next) o->next->prev = o->prev; else lvl.tail = o->prev;
        slot = nullptr;
        alloc_.destroy(o);
    }

    static constexpr const char* name() { return AllocPolicy::name; }

private:
    Level& level(std::int32_t side, std::int32_t price) {
        return levels_[static_cast<std::size_t>(side) * kPriceLevels +
                       static_cast<std::size_t>(price)];
    }

    AllocPolicy alloc_;
    std::vector<Level> levels_;
    std::vector<Order*> by_id_;
};

struct Event {
    std::uint64_t id;
    std::int32_t price;
    std::int32_t qty;
    std::int32_t side;
    bool is_add;
};

// Deterministic order-flow trace: price random-walks around mid, adds cluster
// near the touch, cancels pick a random live order. Same trace replayed for
// both allocator modes.
static std::vector<Event> make_trace(std::size_t n_ops) {
    std::vector<Event> trace;
    trace.reserve(n_ops);
    std::mt19937_64 rng(2024);
    std::vector<std::uint64_t> live_ids;
    live_ids.reserve(kMaxLive);
    std::uint64_t next_id = 1;
    std::int32_t mid = kPriceLevels / 2;

    for (std::size_t i = 0; i < n_ops; ++i) {
        mid += static_cast<std::int32_t>(rng() % 3) - 1;
        mid = std::clamp(mid, 100, kPriceLevels - 100);
        const bool add = live_ids.empty() ||
                         (live_ids.size() < kMaxLive / 2 && (rng() % 10) < 6);
        if (add) {
            const std::int32_t side = static_cast<std::int32_t>(rng() % 2);
            const std::int32_t offset = static_cast<std::int32_t>(rng() % 20);
            const std::int32_t price = side == 0 ? mid - 1 - offset : mid + 1 + offset;
            trace.push_back({next_id, price, static_cast<std::int32_t>(1 + rng() % 100),
                             side, true});
            live_ids.push_back(next_id);
            ++next_id;
        } else {
            const std::size_t victim = rng() % live_ids.size();
            trace.push_back({live_ids[victim], 0, 0, 0, false});
            std::swap(live_ids[victim], live_ids.back());
            live_ids.pop_back();
        }
    }
    return trace;
}

struct Result {
    double add_p50, add_p99, add_p999;
    double cxl_p50, cxl_p99, cxl_p999;
};

template <typename Book>
static Result run(const std::vector<Event>& trace) {
    Book book;
    std::vector<std::uint64_t> add_c, cxl_c;
    add_c.reserve(trace.size());
    cxl_c.reserve(trace.size());

    for (const Event& e : trace) {
        if (e.is_add) {
            const std::uint64_t t0 = rdtsc();
            book.add(e.id, e.price, e.qty, e.side);
            const std::uint64_t t1 = rdtsc();
            add_c.push_back(t1 - t0);
        } else {
            const std::uint64_t t0 = rdtsc();
            book.cancel(e.id);
            const std::uint64_t t1 = rdtsc();
            cxl_c.push_back(t1 - t0);
        }
    }

    auto pct = [](std::vector<std::uint64_t>& v, double q) {
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(q * (v.size() - 1))] * g_ns_per_cycle;
    };
    Result r{};
    r.add_p50 = pct(add_c, 0.50); r.add_p99 = pct(add_c, 0.99); r.add_p999 = pct(add_c, 0.999);
    r.cxl_p50 = pct(cxl_c, 0.50); r.cxl_p99 = pct(cxl_c, 0.99); r.cxl_p999 = pct(cxl_c, 0.999);
    return r;
}

int main() {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), 1);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    calibrate();

    constexpr std::size_t kOps = 1'000'000;
    const auto trace = make_trace(kOps);
    std::size_t adds = 0;
    for (const auto& e : trace) adds += e.is_add;
    std::printf("order book demo: %zu ops (%zu adds, %zu cancels), Order = 64 B\n",
                kOps, adds, kOps - adds);

    // Warmup pass for each mode, then the measured pass.
    (void)run<OrderBook<HeapPolicy>>(trace);
    const Result heap = run<OrderBook<HeapPolicy>>(trace);
    (void)run<OrderBook<PoolPolicy>>(trace);
    const Result pool = run<OrderBook<PoolPolicy>>(trace);

    std::printf("\n  %-18s %10s %10s %10s %10s %10s %10s\n", "",
                "add p50", "add p99", "add p99.9", "cxl p50", "cxl p99", "cxl p99.9");
    std::printf("  %-18s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f   (ns)\n",
                OrderBook<HeapPolicy>::name(), heap.add_p50, heap.add_p99,
                heap.add_p999, heap.cxl_p50, heap.cxl_p99, heap.cxl_p999);
    std::printf("  %-18s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f   (ns)\n",
                OrderBook<PoolPolicy>::name(), pool.add_p50, pool.add_p99,
                pool.add_p999, pool.cxl_p50, pool.cxl_p99, pool.cxl_p999);
    std::printf("\n  add p99 change: %+.1f%%   cancel p99 change: %+.1f%%\n",
                100.0 * (pool.add_p99 - heap.add_p99) / heap.add_p99,
                100.0 * (pool.cxl_p99 - heap.cxl_p99) / heap.cxl_p99);
    return 0;
}
