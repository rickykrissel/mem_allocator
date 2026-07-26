// Latency benchmark: hft::Pool vs malloc/free for order-book-style allocation
// patterns. Reports per-operation latency percentiles (p50/p99/p99.9) — tail
// latency, not throughput averages, is the number trading firms live by.
//
// Methodology notes:
//  * Per-op timing uses rdtsc (serialized enough for ~ns-scale ops by the
//    back-to-back measurement style); cycles are converted to ns by
//    calibrating against steady_clock.
//  * The median cost of an empty rdtsc/rdtsc pair is measured first and
//    subtracted from every sample (clamped at zero).
//  * malloc/free are called through volatile function pointers so the
//    compiler cannot pair-elide them (GCC will happily delete a
//    malloc-then-free of unused memory).
//  * DoNotOptimize/ClobberMemory are the Google-Benchmark-style escape
//    hatches against dead-code elimination.
//  * The thread is pinned to one core to keep rdtsc monotonic per-run and to
//    reduce scheduling noise.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <x86intrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "hftalloc/arena.hpp"
#include "hftalloc/pool.hpp"

// ---------------------------------------------------------------- utilities

template <typename T>
inline void DoNotOptimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}
inline void ClobberMemory() { asm volatile("" : : : "memory"); }

static inline std::uint64_t rdtsc() { return __rdtsc(); }

// malloc/free behind volatile pointers: the optimizer must assume they could
// be anything, so it cannot elide the calls.
static void* (*volatile g_malloc)(std::size_t) = std::malloc;
static void (*volatile g_free)(void*) = std::free;

static double g_ns_per_cycle = 0.0;
static std::uint64_t g_timer_overhead = 0;

static void calibrate() {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const std::uint64_t c0 = rdtsc();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - t0).count() < 200) {}
    const std::uint64_t c1 = rdtsc();
    const auto t1 = clock::now();
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    g_ns_per_cycle = ns / static_cast<double>(c1 - c0);

    std::vector<std::uint64_t> probe(4096);
    for (auto& s : probe) {
        const std::uint64_t a = rdtsc();
        const std::uint64_t b = rdtsc();
        s = b - a;
    }
    std::sort(probe.begin(), probe.end());
    g_timer_overhead = probe[probe.size() / 2];
}

struct Percentiles {
    double p50, p99, p999, max;
};

static Percentiles percentiles(std::vector<std::uint64_t>& cycles) {
    std::sort(cycles.begin(), cycles.end());
    auto at = [&](double q) {
        const auto idx = static_cast<std::size_t>(q * (cycles.size() - 1));
        return cycles[idx] * g_ns_per_cycle;
    };
    return {at(0.50), at(0.99), at(0.999), cycles.back() * g_ns_per_cycle};
}

static void print_row(const char* name, const Percentiles& p) {
    std::printf("  %-28s %8.1f %8.1f %9.1f %10.1f\n", name, p.p50, p.p99, p.p999, p.max);
}

static void print_header(const char* title) {
    std::printf("\n%s\n", title);
    std::printf("  %-28s %8s %8s %9s %10s\n", "", "p50/ns", "p99/ns", "p99.9/ns", "max/ns");
}

static inline std::uint64_t clamp_sub(std::uint64_t a, std::uint64_t b) {
    return a > b ? a - b : 0;
}

// -------------------------------------------------------------- workloads

constexpr std::size_t kBlock = 64;          // sizeof(Order) in the demo book
constexpr std::size_t kOps = 200'000;       // samples per workload
constexpr std::size_t kWindow = 1024;       // live-set size for burst patterns

using BenchPool = hft::Pool<kBlock, 16>;

// Workload 1: steady-state churn — allocate, touch, free, thousands of times.
// This is the order-book pattern: an order arrives, gets cancelled/filled.
template <typename AllocFn, typename FreeFn>
static void churn(AllocFn&& alloc, FreeFn&& dealloc,
                  std::vector<std::uint64_t>& alloc_ns,
                  std::vector<std::uint64_t>& free_ns) {
    alloc_ns.clear(); free_ns.clear();
    alloc_ns.reserve(kOps); free_ns.reserve(kOps);
    for (std::size_t i = 0; i < kOps; ++i) {
        std::uint64_t t0 = rdtsc();
        void* p = alloc();
        std::uint64_t t1 = rdtsc();
        std::memset(p, static_cast<int>(i), kBlock);  // touch: realistic use
        ClobberMemory();
        std::uint64_t t2 = rdtsc();
        dealloc(p);
        std::uint64_t t3 = rdtsc();
        alloc_ns.push_back(clamp_sub(t1 - t0, g_timer_overhead));
        free_ns.push_back(clamp_sub(t3 - t2, g_timer_overhead));
    }
}

// Workload 2: burst patterns — allocate a window of kWindow blocks, then free
// them in LIFO / FIFO / random order. Free ordering is where malloc's
// bookkeeping shows; the pool does not care.
enum class FreeOrder { LIFO, FIFO, Random };

template <typename AllocFn, typename FreeFn>
static void burst(AllocFn&& alloc, FreeFn&& dealloc, FreeOrder order,
                  std::vector<std::uint64_t>& free_ns) {
    free_ns.clear();
    free_ns.reserve(kOps);
    std::vector<void*> live(kWindow);
    std::vector<std::size_t> idx(kWindow);
    std::mt19937_64 rng(42);
    for (std::size_t round = 0; round < kOps / kWindow; ++round) {
        for (std::size_t i = 0; i < kWindow; ++i) {
            live[i] = alloc();
            std::memset(live[i], 1, 8);
        }
        for (std::size_t i = 0; i < kWindow; ++i) idx[i] = i;
        if (order == FreeOrder::LIFO) std::reverse(idx.begin(), idx.end());
        else if (order == FreeOrder::Random) std::shuffle(idx.begin(), idx.end(), rng);
        for (std::size_t i = 0; i < kWindow; ++i) {
            void* p = live[idx[i]];
            std::uint64_t t0 = rdtsc();
            dealloc(p);
            std::uint64_t t1 = rdtsc();
            free_ns.push_back(clamp_sub(t1 - t0, g_timer_overhead));
        }
    }
}

// Workload 3: mixed random trace — 60% add / 40% cancel against a live set,
// like replayed market activity. Measures the alloc side.
template <typename AllocFn, typename FreeFn>
static void mixed_trace(AllocFn&& alloc, FreeFn&& dealloc,
                        std::vector<std::uint64_t>& alloc_ns) {
    alloc_ns.clear();
    alloc_ns.reserve(kOps);
    std::vector<void*> live;
    live.reserve(kWindow * 4);
    std::mt19937_64 rng(1234);
    std::size_t done = 0;
    while (done < kOps) {
        const bool add = live.empty() || (live.size() < kWindow * 4 && (rng() % 10) < 6);
        if (add) {
            std::uint64_t t0 = rdtsc();
            void* p = alloc();
            std::uint64_t t1 = rdtsc();
            std::memset(p, 7, 8);
            live.push_back(p);
            alloc_ns.push_back(clamp_sub(t1 - t0, g_timer_overhead));
            ++done;
        } else {
            const std::size_t victim = rng() % live.size();
            std::swap(live[victim], live.back());
            dealloc(live.back());
            live.pop_back();
        }
    }
    for (void* p : live) dealloc(p);
}

// Amortized mean via batched timing: the timer sits outside a loop of kWindow
// operations, so sub-resolution per-op costs (a pool alloc is ~4 cycles,
// under the ~32-cycle rdtsc overhead) still measure accurately.
template <typename AllocFn, typename FreeFn>
static std::pair<double, double> batched_mean(AllocFn&& alloc, FreeFn&& dealloc) {
    std::vector<void*> live(kWindow);
    std::uint64_t alloc_cycles = 0, free_cycles = 0;
    const std::size_t rounds = kOps / kWindow;
    for (std::size_t r = 0; r < rounds; ++r) {
        std::uint64_t t0 = rdtsc();
        for (std::size_t i = 0; i < kWindow; ++i) {
            live[i] = alloc();
            DoNotOptimize(live[i]);
        }
        std::uint64_t t1 = rdtsc();
        alloc_cycles += t1 - t0;
        t0 = rdtsc();
        for (std::size_t i = 0; i < kWindow; ++i) dealloc(live[i]);
        t1 = rdtsc();
        free_cycles += t1 - t0;
    }
    const double n = static_cast<double>(rounds * kWindow);
    return {alloc_cycles * g_ns_per_cycle / n, free_cycles * g_ns_per_cycle / n};
}

// ------------------------------------------------- locality (second-order win)

// The allocator's biggest win often isn't allocation cost — it's what it does
// to every downstream access. Pool blocks are contiguous; malloc'd nodes end
// up scattered across the heap once real fragmentation exists. Build the same
// linked list both ways and measure traversal.
struct ListNode {
    ListNode* next;
    std::uint64_t payload[7];  // 64 bytes total
};
static_assert(sizeof(ListNode) == 64);

static double traverse_ns_per_node(ListNode* head, std::size_t n, int reps) {
    std::uint64_t sum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        for (ListNode* p = head; p; p = p->next) sum += p->payload[0];
    }
    const auto t1 = std::chrono::steady_clock::now();
    DoNotOptimize(sum);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return ns / (static_cast<double>(n) * reps);
}

static void locality_benchmark() {
    constexpr std::size_t kNodes = 100'000;
    constexpr int kReps = 200;
    std::mt19937_64 rng(7);

    // malloc case: interleave node allocations with junk allocations of
    // varying size, freeing some junk as we go — the fragmentation any
    // long-running process accumulates. Nodes land scattered.
    std::vector<void*> junk;
    std::vector<ListNode*> heap_nodes(kNodes);
    for (std::size_t i = 0; i < kNodes; ++i) {
        heap_nodes[i] = static_cast<ListNode*>(g_malloc(sizeof(ListNode)));
        heap_nodes[i]->payload[0] = i;
        junk.push_back(g_malloc(32 + rng() % 480));
        if (junk.size() > 64) {
            const std::size_t victim = rng() % junk.size();
            g_free(junk[victim]);
            junk[victim] = junk.back();
            junk.pop_back();
        }
    }
    for (void* j : junk) g_free(j);

    // pool case: same logical list, nodes from a fresh pool (contiguous slab).
    hft::Pool<sizeof(ListNode), alignof(ListNode)> pool(kNodes);
    std::vector<ListNode*> pool_nodes(kNodes);
    for (std::size_t i = 0; i < kNodes; ++i) {
        pool_nodes[i] = ::new (pool.allocate()) ListNode{};
        pool_nodes[i]->payload[0] = i;
    }

    for (std::size_t i = 0; i + 1 < kNodes; ++i) {
        heap_nodes[i]->next = heap_nodes[i + 1];
        pool_nodes[i]->next = pool_nodes[i + 1];
    }
    heap_nodes.back()->next = nullptr;
    pool_nodes.back()->next = nullptr;

    const double heap_ns = traverse_ns_per_node(heap_nodes[0], kNodes, kReps);
    const double pool_ns = traverse_ns_per_node(pool_nodes[0], kNodes, kReps);

    std::printf("\nLocality: traverse a %zu-node/64B linked list, %d passes\n",
                kNodes, kReps);
    std::printf("  %-28s %8.2f ns/node\n", "malloc (fragmented heap)", heap_ns);
    std::printf("  %-28s %8.2f ns/node\n", "pool (contiguous slab)", pool_ns);
    std::printf("  %-28s %8.2fx\n", "traversal speedup", heap_ns / pool_ns);
    std::printf("  (on Linux, confirm with: perf stat -e cache-misses,LLC-load-misses ./bench)\n");

    for (auto* n : heap_nodes) g_free(n);
    for (auto* n : pool_nodes) pool.deallocate(n);
}

// ----------------------------------------------------------- arena benchmark

static void arena_benchmark() {
    // Per-event scratch: allocate a burst of temporaries, reset. The arena's
    // "free" is one pointer write for the entire event.
    constexpr std::size_t kEvents = 20'000;
    constexpr std::size_t kAllocsPerEvent = 32;
    hft::Arena arena(kAllocsPerEvent * 128);
    std::vector<std::uint64_t> samples;
    samples.reserve(kEvents * kAllocsPerEvent);

    for (std::size_t e = 0; e < kEvents; ++e) {
        for (std::size_t i = 0; i < kAllocsPerEvent; ++i) {
            std::uint64_t t0 = rdtsc();
            void* p = arena.allocate(64, 16);
            std::uint64_t t1 = rdtsc();
            DoNotOptimize(p);
            samples.push_back(clamp_sub(t1 - t0, g_timer_overhead));
        }
        arena.reset();
    }
    print_header("Arena bump allocation (64B, per-event reset)");
    print_row("arena allocate", percentiles(samples));
}

// ------------------------------------------------------------------- driver

int main() {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), 1);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    calibrate();
    std::printf("hftalloc benchmark — block size %zu B, %zu ops/workload\n", kBlock, kOps);
    std::printf("timer: rdtsc, %.4f ns/cycle, overhead %llu cycles (subtracted)\n",
                g_ns_per_cycle, static_cast<unsigned long long>(g_timer_overhead));
    std::printf("note: per-op resolution is ~%.0f ns; percentile 0.0 = below timer resolution\n",
                g_timer_overhead * g_ns_per_cycle);

    BenchPool pool(kOps + kWindow * 8);
    auto pool_alloc = [&] { return pool.allocate(); };
    auto pool_free  = [&](void* p) { pool.deallocate(p); };
    auto mall       = [] { return g_malloc(kBlock); };
    auto mfree      = [](void* p) { g_free(p); };

    std::vector<std::uint64_t> a, f;

    // Warmup both allocators.
    churn(pool_alloc, pool_free, a, f);
    churn(mall, mfree, a, f);

    print_header("Steady-state churn (alloc+touch+free), allocate op");
    churn(pool_alloc, pool_free, a, f);
    auto pool_free_p = percentiles(f);
    print_row("pool", percentiles(a));
    churn(mall, mfree, a, f);
    auto malloc_free_p = percentiles(f);
    print_row("malloc", percentiles(a));

    print_header("Steady-state churn, free op");
    print_row("pool", pool_free_p);
    print_row("malloc", malloc_free_p);

    print_header("Burst free, LIFO order (1024-block windows)");
    burst(pool_alloc, pool_free, FreeOrder::LIFO, f);
    print_row("pool", percentiles(f));
    burst(mall, mfree, FreeOrder::LIFO, f);
    print_row("malloc", percentiles(f));

    print_header("Burst free, FIFO order");
    burst(pool_alloc, pool_free, FreeOrder::FIFO, f);
    print_row("pool", percentiles(f));
    burst(mall, mfree, FreeOrder::FIFO, f);
    print_row("malloc", percentiles(f));

    print_header("Burst free, random order");
    burst(pool_alloc, pool_free, FreeOrder::Random, f);
    print_row("pool", percentiles(f));
    burst(mall, mfree, FreeOrder::Random, f);
    print_row("malloc", percentiles(f));

    print_header("Mixed trace (60% add / 40% cancel), allocate op");
    mixed_trace(pool_alloc, pool_free, a);
    print_row("pool", percentiles(a));
    mixed_trace(mall, mfree, a);
    print_row("malloc", percentiles(a));

    const auto [pa, pf] = batched_mean(pool_alloc, pool_free);
    const auto [ma, mf] = batched_mean(mall, mfree);
    std::printf("\nAmortized mean cost (batched timing, %zu-op windows)\n", kWindow);
    std::printf("  %-28s alloc %6.2f ns   free %6.2f ns\n", "pool", pa, pf);
    std::printf("  %-28s alloc %6.2f ns   free %6.2f ns\n", "malloc", ma, mf);

    arena_benchmark();
    locality_benchmark();
    return 0;
}
