---
title: "Histogram with Atomics"
description: "Compute a binned histogram over an input array using atomic operations, then optimize with per-block privatization."
number: 6
difficulty: "Medium"
topic: "Atomics"
tags: ["atomics", "shared memory", "contention"]
draft: true
---

## Problem Statement

Given an input array `data` of `N` elements and a number of bins `NUM_BINS`, compute a histogram: for each element, determine which bin it falls into and increment that bin's counter. The output is an integer array `histo` of length `NUM_BINS` where `histo[b]` equals the number of input elements mapping to bin `b`.

For concreteness, assume the input values are non-negative integers and the bin index is computed as `bin = data[i] % NUM_BINS` (or `data[i] / divisor` for a range partition). The core challenge is that many threads may want to increment the *same* bin simultaneously, which is a read-modify-write race.

## Constraints & Assumptions

- `N` can be large (millions of elements); `NUM_BINS` is small to moderate (e.g. 8 to 4096).
- Input values are non-negative and the mapping from value to bin is a pure function.
- `histo` must be zero-initialized before accumulation (via `cudaMemset` or a separate clear kernel).
- A warp is 32 threads; shared memory is split into 32 banks. These are standard on current NVIDIA architectures but bank count/atomic throughput is architecture-dependent.
- We target correctness first, then throughput. No assumptions about input distribution unless stated (skewed inputs change contention behavior significantly).

## Hints

<details><summary>Hint 1</summary>

Multiple threads incrementing the same counter is a classic data race. CUDA provides `atomicAdd(&histo[bin], 1)` which performs the read-modify-write as a single indivisible operation. Start with a naive kernel where every thread does one global `atomicAdd`.

</details>

<details><summary>Hint 2</summary>

The naive version serializes all increments to a hot bin in *global* memory. Think about giving each block its own private copy of the histogram in shared memory. Threads in a block contend only with each other (and shared-memory atomics are much faster), then each block does one `atomicAdd` per bin to global memory at the end.

</details>

<details><summary>Hint 3</summary>

Use a grid-stride loop so each thread processes multiple elements, which amortizes launch overhead and keeps the privatized shared histogram resident longer. Remember to `__syncthreads()` after zeroing the shared histogram and again before flushing it to global memory.

</details>

## Solution Approach

**Naive approach.** Launch one thread per element. Each thread computes its bin and calls `atomicAdd(&histo[bin], 1)` directly on global memory. This is correct but every conflicting increment to a popular bin is serialized at the L2/global level, and with skewed data a single bin can bottleneck the entire grid.

**Privatization (the optimization).** Each block allocates a `NUM_BINS`-entry histogram in shared memory:

1. Cooperatively zero the shared histogram, then `__syncthreads()`.
2. Each thread walks the input with a grid-stride loop, doing `atomicAdd` into the *shared* histogram. Atomics now contend only among the (≤1024) threads of one block, on fast on-chip memory.
3. `__syncthreads()`, then cooperatively flush: each thread adds a slice of the shared bins into global memory with `atomicAdd(&histo[b], local[b])`.

This reduces global atomic traffic from O(N) operations to O(num_blocks × NUM_BINS), a large reduction when N ≫ NUM_BINS. Privatization only works when `NUM_BINS` fits in shared memory (e.g. 4096 ints = 16 KB).

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define NUM_BINS 256

// Privatized histogram: per-block shared-memory sub-histogram,
// then a single atomicAdd per bin to global memory.
__global__ void histogram_privatized(const unsigned int* data,
                                     int N,
                                     unsigned int* histo) {
    // Shared sub-histogram, one set of bins per block.
    __shared__ unsigned int local_histo[NUM_BINS];

    // 1) Cooperatively zero the shared histogram.
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        local_histo[b] = 0;
    }
    __syncthreads(); // ensure all bins are cleared before any increment

    // 2) Grid-stride loop: each thread processes many elements.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        unsigned int bin = data[i] % NUM_BINS;   // value -> bin mapping
        atomicAdd(&local_histo[bin], 1u);        // fast shared-memory atomic
    }
    __syncthreads(); // all threads finished updating shared histogram

    // 3) Flush shared sub-histogram into the global histogram.
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        // One global atomic per bin per block, instead of one per element.
        atomicAdd(&histo[b], local_histo[b]);
    }
}

// Host launch snippet.
void launch_histogram(const unsigned int* d_data, int N, unsigned int* d_histo) {
    cudaMemset(d_histo, 0, NUM_BINS * sizeof(unsigned int)); // clear output
    int threads = 256;
    // Cap blocks; grid-stride loop handles arbitrarily large N.
    int blocks = min((N + threads - 1) / threads, 1024);
    histogram_privatized<<<blocks, threads>>>(d_data, N, d_histo);
    cudaDeviceSynchronize();
}
```

## Performance Notes

- **Memory-bound.** The work per element is trivial (a modulo and an increment), so throughput is limited by reading `data` from global memory. Ensure the input read is **coalesced**: consecutive threads read consecutive addresses, which the grid-stride layout above provides.
- **Atomic contention is the central issue.** The naive global-atomic version serializes conflicting updates. With a skewed distribution (e.g. most values hit one bin), a single bin becomes a global hotspot. Privatization moves the hot contention into shared memory, where atomics are far cheaper and contention is bounded by one block's threads.
- **Privatization tradeoff.** Global atomic traffic drops from O(N) to O(num_blocks × NUM_BINS). The cost is shared memory usage (`NUM_BINS × 4` bytes), which limits **occupancy** if `NUM_BINS` is large. If `NUM_BINS` exceeds shared capacity, fall back to global atomics or use multiple passes over bin ranges.
- **Further optimizations.** For very skewed data, replicate the shared histogram several times to spread intra-block contention. Aggregating increments within a warp (warp-level vote/reduction so each warp does fewer atomics) reduces contention further. Speedup figures here are illustrative; always profile with the real data distribution.

## Interview Follow-ups

- How would the privatized approach change if `NUM_BINS` were too large to fit a full sub-histogram in shared memory?
- Your input is extremely skewed (90% of values land in one bin). What additional techniques reduce the resulting atomic contention?
- What is the difference in cost and semantics between a shared-memory `atomicAdd` and a global-memory `atomicAdd`?
- How would you extend this to compute histograms for many independent rows (a batched histogram) efficiently?
