# hftalloc — pool & arena allocators, benchmarked against malloc

A custom memory allocator project built around the allocation patterns of a
limit order book: a fixed-size **pool allocator** with an intrusive free list,
a **monotonic arena** for per-event scratch memory, an **STL/pmr adapter**,
debug **instrumentation** (canaries, poisoning, double-free and leak
detection), and a **latency-percentile benchmark harness** with an order-book
integration demo.

Header-only, C++20, no dependencies.

```
include/hftalloc/
  pool.hpp         Pool<BlockSize, Align> + ObjectPool<T>  (free-list pool)
  arena.hpp        Arena (bump allocator, reset/rewind/Scope)
  stl_adapter.hpp  PoolResource (std::pmr::memory_resource) + PoolAllocator<T>
tests/test_main.cpp    56 checks incl. all debug-instrumentation paths
bench/bench.cpp        rdtsc latency-percentile harness
demo/order_book.cpp    limit order book, pool vs new/delete
```

## Build & run

Windows (MSYS2 g++):

```
powershell -ExecutionPolicy Bypass -File build.ps1
build\tests.exe
build\bench.exe
build\order_book.exe
```

Linux / WSL:

```
make test bench          # correctness + benchmarks
make asan                # tests under AddressSanitizer + UBSan
make valgrind            # tests under valgrind --leak-check=full
make perf                # bench under perf stat (cache-miss counts)
```

## Measured results

Machine: Windows 11, MSYS2 GCC 14.2, `-O2 -march=native`, thread pinned to one
core. Block size 64 B (one `Order`), 200k ops per workload.

**Allocation cost** (amortized mean, batched timing):

| operation | pool | malloc |
|---|---|---|
| allocate 64 B | **2.6 ns** | 57.1 ns |
| free | **1.1 ns** | 26.9 ns |

**Tail latency of free, by free ordering** (per-op rdtsc; the pool does not
care about ordering, malloc's bookkeeping does):

| workload | pool p99 | pool p99.9 | malloc p99 | malloc p99.9 |
|---|---|---|---|---|
| LIFO free | <10 ns | 10 ns | 30 ns | **3,136 ns** |
| FIFO free | <10 ns | 10 ns | 30 ns | **6,422 ns** |
| random free | <10 ns | 10 ns | 30 ns | **4,629 ns** |
| mixed 60/40 trace (alloc op) | <10 ns | 70 ns | 70 ns | 100 ns |

**The second-order win — locality.** 100k 64-byte linked-list nodes,
traversed 200 times. Pool nodes sit contiguously in one slab; malloc'd nodes
were interleaved with junk allocations to create realistic fragmentation:

| | ns per node |
|---|---|
| malloc (fragmented heap) | 4.22 |
| pool (contiguous slab) | **1.20** |

**3.5× traversal speedup** from allocation placement alone — the allocator's
biggest win isn't allocation cost, it's what it does to every downstream
access. (Verify with `make perf` on Linux: the gap is cache misses.)

**Integration demo** — same order book, same 1M-event deterministic trace,
only the `Order` allocator changes:

| | add p50 | add p99 | add p99.9 | cancel p50 | cancel p99 |
|---|---|---|---|---|---|
| new/delete | 40.1 ns | 220.4 ns | 410.8 ns | 59.8 ns | 430.8 ns |
| ObjectPool | **10.0 ns** | **100.2 ns** | **300.6 ns** | **20.0 ns** | 400.8 ns |

Swapping the book's order objects onto the pool cut **add p99 by 54%**.
Cancel p99 moved only 7% — cancels are dominated by the cache miss of
touching a random price level, which the allocator can't fix (and the
locality table above shows what it *can* fix).

## Design decisions

**Free list inside the blocks.** A free block's storage holds the pointer to
the next free block (`FreeNode` placement-new'd into it) — unused memory is
free real estate, so the allocator needs zero metadata per block. Allocate =
pop head, free = push head: O(1), two pointer writes, no search, no
coalescing, no syscall. This is why pools beat malloc for hot-path object
churn: malloc must handle arbitrary sizes, so it maintains size-class bins,
may lock, and may enter the kernel via `brk`/`mmap`.

**Exhaustion policy is explicit** (`Exhaustion::Fail | Grow`). Trading
systems pre-size everything at startup and treat exhaustion as a bug — *no
allocation on the hot path, ever*. `Fail` throws (or `try_allocate` returns
nullptr); `Grow` chains a new slab for general-purpose use. The order-book
demo uses `Fail` with capacity fixed at startup.

**Alignment.** Blocks are aligned to `max(Alignment, alignof(FreeNode))`;
slabs come from `::operator new(size, std::align_val_t)`. `ObjectPool<T>`
instantiates `Pool<sizeof(T), alignof(T)>` so any over-aligned `T` just works.

**LIFO reuse is deliberate**: the most recently freed block is the next one
handed out, and it's still hot in cache.

**Arena tradeoffs.** `Arena::allocate` is a pointer bump plus alignment
round-up; there is no per-object free — `reset()` releases everything at
once, `Arena::Scope` gives RAII save/restore for nested scratch scopes.
Because destructors are never run, `create<T>()` `static_assert`s that `T` is
trivially destructible; that constraint *is* the contract of a monotonic
allocator (same reason `std::pmr::monotonic_buffer_resource::release` doesn't
run destructors).

**STL adapter and the rebind lesson.** `PoolResource` is a
`std::pmr::memory_resource` backed by power-of-two size-class pools
(16…512 B) with `::operator new` upstream fallback, so it plugs into
`std::pmr::*` containers directly; `PoolAllocator<T>` is the classic
Allocator-requirements adapter over the same resource for pre-pmr container
types. The size classes exist because containers don't allocate the type you
named: `std::map<K,V>` **rebinds** the allocator to its red-black-tree node
type and allocates that. The resource keeps per-class hit counters so you can
watch it happen (`tests/test_main.cpp: test_stl_map_rebind`).

**Instrumentation (`-DHFT_DEBUG`)** — what separates a toy from an
engineered component:

- front/back **canary** words per block, checked on both allocate and free →
  buffer overrun detection
- freed blocks **poisoned with `0xDEADBEEF`**; the pattern is verified when
  the block is next handed out → use-after-free *write* detection
- a sidecar **state byte per block** → O(1) double-free and
  foreign/misaligned-pointer detection, no free-list scan
- **leak check** at pool destruction (allocs − frees must be 0)
- violations route through a replaceable handler (default: print + abort), so
  the tests can assert that each detection actually fires

Release builds compile all of it out; the hot path is untouched.

## Benchmark methodology

- Per-op latency via `rdtsc`, converted to ns by calibrating against
  `steady_clock`; the median cost of an empty rdtsc pair (~32 cycles ≈ 10 ns)
  is measured and subtracted, so "0.0" in the tables means *below timer
  resolution*. Amortized means come from batched timing (timer outside a
  1024-op loop), which resolves sub-overhead costs accurately.
- **Percentiles, not averages** — p50/p99/p99.9 per operation. Tail latency
  is the number trading firms live by; malloc's p50 looks fine, its p99.9
  under FIFO frees is 640× the pool's.
- `malloc`/`free` are called through `volatile` function pointers so GCC
  cannot pair-elide an alloc-then-free; Google-Benchmark-style
  `DoNotOptimize`/`ClobberMemory` barriers guard the measured work.
- Thread pinned to core 0, warmup pass before every measured pass, identical
  deterministic traces replayed for both allocators.

## Interview talking points this project earns

- **Placement `new` vs `new` expressions, explicit destructor calls** —
  `ObjectPool::create/destroy` and the free-list node are exactly the
  raw-storage/object-lifetime split.
- **Strict aliasing & `std::launder`** — canaries and poison are read/written
  with `memcpy` (those bytes never hold a live `uint64_t` object); the free
  list is legal because `FreeNode` is placement-new'd into the storage before
  it's read. This project is where "when would you actually need
  `std::launder`?" stops being abstract.
- **Alignment rules** — `alignas`, `std::align_val_t`, why the debug header
  is a full alignment quantum.
- **Allocator rebind & `std::pmr`** — why `std::map` never allocates the type
  you gave it, and how `memory_resource` replaced the rebind dance.
- **Tail latency vs throughput** — why p99.9 under adversarial free ordering
  is the honest benchmark, and why the locality win (3.5× traversal) dwarfs
  the allocation-cost win in real systems.

## Stretch goals

- Thread-local pools with a global fallback — tcmalloc's architecture in
  miniature; introduces false sharing and cache-line padding questions.
- Compare against jemalloc/tcmalloc on Linux (`LD_PRELOAD`) so the baseline
  isn't only the system allocator.
- Replay a real ITCH/OUCH market-data trace through the order book demo.
