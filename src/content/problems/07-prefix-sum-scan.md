---
title: "Prefix Sum (Parallel Scan)"
description: "Compute an inclusive/exclusive prefix sum using the work-efficient Blelloch scan with up-sweep and down-sweep phases."
number: 7
difficulty: "Hard"
topic: "Scan"
tags: ["scan", "prefix sum", "shared memory"]
draft: true
---

## Problem Statement

Given an input array `x` of `N` elements, compute its prefix sum (scan).

- **Inclusive scan:** `out[i] = x[0] + x[1] + ... + x[i]`.
- **Exclusive scan:** `out[i] = x[0] + x[1] + ... + x[i-1]`, with `out[0] = 0` (identity).

Scan is a fundamental parallel building block (used in stream compaction, radix sort, sparse matrix operations). The challenge is that it appears inherently sequential — each output depends on all prior inputs — yet it parallelizes with O(N) work and O(log N) depth.

This problem focuses on a **single-block, work-efficient Blelloch scan** in shared memory, then explains how to scale to multiple blocks.

## Constraints & Assumptions

- The operator is `+` (associative, with identity 0). Scan generalizes to any associative operator.
- The classic single-block Blelloch kernel handles up to `2 × blockDim.x` elements (each thread owns 2 elements). For larger `N`, a multi-block strategy is required.
- A warp is 32 threads; shared memory has 32 banks, so naive indexing causes bank conflicts — production code adds padding (conflict-free offset), noted but kept simple here for clarity.
- `N` is assumed a power of two for the in-block version; otherwise pad with identity elements.
- Float addition is not perfectly associative; for large `N` the reordering can change low-order bits.

## Hints

<details><summary>Hint 1</summary>

A naive Hillis-Steele scan is simple (each step adds the element `2^d` positions back) but does O(N log N) total work. "Work-efficient" means matching the O(N) work of the sequential algorithm. That is what the Blelloch scan achieves with two phases.

</details>

<details><summary>Hint 2</summary>

Blelloch scan treats the array as a balanced binary tree. **Up-sweep (reduce):** walk up the tree, computing partial sums into the right children, ending with the total sum at the root. **Down-sweep:** set the root to identity (0), then walk down, at each node passing the left child's old value to the right and the sum to the left. The result is an *exclusive* scan.

</details>

<details><summary>Hint 3</summary>

For `N` larger than one block can hold: (1) each block scans its own chunk and writes its chunk's total sum to a `block_sums` array; (2) scan `block_sums`; (3) add the scanned block-sum prefix back into each block's elements. This is a three-kernel (or recursive) decomposition.

</details>

## Solution Approach

**Work-efficient (Blelloch) scan, two phases, per block:**

1. Load `2 × blockDim.x` elements into shared memory (each thread loads two).
2. **Up-sweep / reduce phase:** for `d = 1, 2, 4, ... < n`, active threads add the element at the left subtree root into the right subtree root. After this phase, `shared[n-1]` holds the total sum.
3. **Clear the last element** to 0 (the exclusive-scan identity at the root).
4. **Down-sweep phase:** for `d = n/2, ..., 1`, each active node swaps and accumulates: the right child becomes left-child-value + right-child-value; the left child receives the old right-child (parent) value.
5. Write results back to global memory. This yields an **exclusive** scan; convert to inclusive by adding the original input element (`inclusive[i] = exclusive[i] + x[i]`) or by shifting.

`__syncthreads()` is required after every sweep step because each step reads values written by other threads in the previous step.

**Multi-block scan:** run the block scan, emit each block's total to `block_sums`, scan `block_sums` (recursively if it is itself large), then a final kernel adds `block_sums[blockIdx-1]` (exclusive prefix of block sums) to every element of each block.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

// Work-efficient exclusive scan of one block's worth of data
// (2 * blockDim.x elements). Also emits the block total to block_sums.
// n must be a power of two and equal to 2 * blockDim.x.
__global__ void blelloch_scan(const float* in, float* out,
                              float* block_sums, int n) {
    extern __shared__ float temp[];   // size n floats
    int tid = threadIdx.x;
    int offset = 1;

    // Each thread loads two elements into shared memory.
    int ai = 2 * tid;
    int bi = 2 * tid + 1;
    int base = blockIdx.x * n;
    temp[ai] = in[base + ai];
    temp[bi] = in[base + bi];

    // --- Up-sweep (reduce): build partial sums up the tree. ---
    for (int d = n >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int i = offset * (2 * tid + 1) - 1;   // left child root
            int j = offset * (2 * tid + 2) - 1;   // right child root
            temp[j] += temp[i];                   // accumulate into right
        }
        offset *= 2;
    }

    // Save the total sum, then clear the root to identity for exclusive scan.
    if (tid == 0) {
        if (block_sums) block_sums[blockIdx.x] = temp[n - 1];
        temp[n - 1] = 0.0f;
    }

    // --- Down-sweep: distribute prefixes down the tree. ---
    for (int d = 1; d < n; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int i = offset * (2 * tid + 1) - 1;
            int j = offset * (2 * tid + 2) - 1;
            float t = temp[i];      // save left child
            temp[i] = temp[j];      // left gets parent's value
            temp[j] += t;           // right gets parent + old left
        }
    }
    __syncthreads();

    // Write exclusive-scan results back to global memory.
    out[base + ai] = temp[ai];
    out[base + bi] = temp[bi];
}

// Host launch snippet (single block shown; multi-block adds two more
// kernels: scan block_sums, then add the scanned block_sums back).
void launch_scan(const float* d_in, float* d_out, int n /* = 2*threads */) {
    int threads = n / 2;                 // each thread handles 2 elements
    size_t shmem = n * sizeof(float);
    blelloch_scan<<<1, threads, shmem>>>(d_in, d_out, nullptr, n);
    cudaDeviceSynchronize();
}
```

## Performance Notes

- **Memory-bound with O(N) work.** The work-efficient formulation does ~2N additions vs. the N log N of Hillis-Steele, so it moves less data and does less arithmetic — important at scale.
- **Bank conflicts.** Indices of the form `offset * (2*tid+k) - 1` cause shared-memory bank conflicts as `offset` grows, because strides become multiples of 32. Production scans add a conflict-free padding macro (`CONFLICT_FREE_OFFSET`) to spread accesses across the 32 banks. This is architecture-dependent.
- **Occupancy.** Shared memory usage (`n` floats per block) and the two-element-per-thread layout limit how many blocks co-reside on an SM. Keep block size tuned to the device.
- **Synchronization overhead.** Each sweep step needs `__syncthreads()`, giving O(log N) barriers. For small arrays a single warp can scan with `__shfl_up_sync` and no barriers, which is faster.
- **Multi-block cost.** The three-pass decomposition reads/writes the data multiple times; the recursive block-sum scan is cheap because `block_sums` is tiny. Any speedup numbers are illustrative — profile on the target GPU.

## Interview Follow-ups

- What is the difference between inclusive and exclusive scan, and how do you convert one to the other?
- Compare Hillis-Steele and Blelloch scans in terms of total work, depth, and step efficiency. When would you prefer each?
- How do you extend a single-block scan to arbitrarily large arrays, and what is the cost of each pass?
- Why do bank conflicts arise in the tree-indexed shared accesses, and how does padding eliminate them?
