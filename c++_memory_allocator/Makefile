# Makefile for Linux / WSL / macOS. On Windows use build.ps1 instead.
CXX      ?= g++
CXXFLAGS := -std=c++20 -Wall -Wextra -Iinclude
BUILD    := build

all: $(BUILD)/tests $(BUILD)/bench $(BUILD)/order_book

$(BUILD):
	mkdir -p $(BUILD)

# Tests: debug instrumentation compiled in.
$(BUILD)/tests: tests/test_main.cpp include/hftalloc/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -O1 -g -DHFT_DEBUG $< -o $@

# Benchmarks and demo: release, no instrumentation.
$(BUILD)/bench: bench/bench.cpp include/hftalloc/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -O2 -march=native $< -o $@

$(BUILD)/order_book: demo/order_book.cpp include/hftalloc/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -O2 -march=native $< -o $@

# AddressSanitizer build of the tests — run this on Linux/WSL (MSYS2 GCC does
# not support ASan on Windows).
$(BUILD)/tests_asan: tests/test_main.cpp include/hftalloc/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -O1 -g -DHFT_DEBUG -fsanitize=address,undefined $< -o $@

asan: $(BUILD)/tests_asan
	./$(BUILD)/tests_asan

valgrind: $(BUILD)/tests
	valgrind --leak-check=full --error-exitcode=1 ./$(BUILD)/tests

test: $(BUILD)/tests
	./$(BUILD)/tests

bench: $(BUILD)/bench
	./$(BUILD)/bench

# Locality claim verification (Linux only):
#   perf stat -e cache-misses,LLC-load-misses ./build/bench
perf: $(BUILD)/bench
	perf stat -e cache-misses,cache-references ./$(BUILD)/bench

clean:
	rm -rf $(BUILD)

.PHONY: all asan valgrind test bench perf clean
