---
title: "Parallel Reduction (Array Sum)"
description: "Sum all elements of a large array using a parallel tree reduction in shared memory."
number: 3
difficulty: "Medium"
topic: "Reductions"
tags: ["reduction", "shared memory"]
draft: true
---

## Problem Statement

Given an array of `n` floats, compute the scalar sum of all elements. Reduction is the prototypical "many-to-one" parallel primitive (also used for min/max, dot products, norms). The challenge is that the operation is inherently sequential in its data dependency, yet we want to extract parallelism — and to do so without warp divergence, bank conflicts, or excessive synchronization.

Write a CUDA kernel that reduces an array (or a block-sized chunk of it) to a partial sum, and explain how to combine partial sums into the final result.

## Constraints & Assumptions

- Inputs are `float`. Floating-point addition is not associative, so the parallel result may differ in the last bits from a sequential sum — this is expected and acceptable.
- `n` can be much larger than one block can hold; we reduce in two stages (per-block partials, then reduce the partials).
- Standard GPU: **32-thread warps**, **32 shared-memory banks** of 4 bytes each.
- Block size is a power of two (e.g., 256) to make the tree reduction clean.
- Goal: a correct, divergence-free, bank-conflict-free block reduction, with awareness of warp-shuffle optimizations.

## Hints

<details><summary>Hint 1</summary>

Each block loads its slice into shared memory, then repeatedly has half the threads add an element from the other half, halving the active count each step: a binary tree of depth log2(blockDim). After log2 steps, `sdata[0]` holds the block's sum. You need `__syncthreads()` between steps.

</details>

<details><summary>Hint 2</summary>

How you pick which elements each thread adds matters. The naive "interleaved" scheme (`if (tid % (2*s) == 0)`) makes active threads scattered across each warp, causing severe **warp divergence** and **shared-memory bank conflicts**. Switch to **sequential addressing**: `if (tid < s) sdata[tid] += sdata[tid + s]`, halving `s` each step. Now active threads are contiguous (whole warps active or idle) and accesses are conflict-free.

</details>

<details><summary>Hint 3</summary>

Once the reduction narrows to a single warp (32 threads), `__syncthreads()` and shared memory are overkill. Finish the last steps with **warp-shuffle** intrinsics (`__shfl_down_sync`), which exchange registers directly within a warp — no shared memory, no barrier. Also have each thread sum several global elements during load (grid-stride) so you launch fewer blocks and do more useful work per thread.

</details>

## Solution Approach

**Stage 1 — block reduction.** Each block reduces a chunk of the input to one partial sum:

1. **Load + first add during load.** Instead of one global element per thread, have each thread accumulate multiple elements via a grid-stride loop while reading from global memory. This halves (or more) the number of blocks and is a free reduction step that avoids idle threads.
2. **Shared-memory tree reduction with sequential addressing.** Store each thread's running sum in `sdata[tid]`. Loop `for (s = blockDim/2; s > 0; s >>= 1)`: threads with `tid < s` do `sdata[tid] += sdata[tid + s]`, then `__syncthreads()`. Sequential addressing keeps the active threads packed into low `tid`s, so entire warps go idle together (no intra-warp divergence) and the shared-memory accesses map to distinct banks (no conflicts).
3. **Warp-level finish.** When `s <= 32`, the survivors fit in one warp. Drop the barriers and use `__shfl_down_sync` to reduce within the warp using register-to-register moves.
4. Thread 0 writes the block's partial sum to a global output array indexed by `blockIdx.x`.

**Stage 2 — combine partials.** The per-block partials are themselves an array; reduce them with the same kernel (a second launch), or, if few enough, reduce on the host or with an atomic add.

**Why sequential addressing beats interleaved.** Interleaved addressing (`tid % (2*s) == 0`) keeps thread 0, 2, 4, ... active — these are spread across every warp, so each warp has a mix of active and inactive lanes (divergence) and the strided shared accesses collide in banks. Sequential addressing makes the active set a contiguous prefix, so a warp is either fully active or fully retired, and `sdata[tid]` / `sdata[tid+s]` land in separate banks.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define BLOCK 256  // power of two

// Warp-level reduction using shuffles: no shared mem, no __syncthreads().
__inline__ __device__ float warpReduceSum(float val) {
    // Each step adds the value from a lane 'offset' higher in the warp.
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;  // lane 0 of the warp holds the warp's sum
}

__global__ void reduceSum(const float* __restrict__ in, float* out, int n) {
    __shared__ float sdata[BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // (1) First reduction during load: each thread sums many global elements.
    float sum = 0.0f;
    for (int i = idx; i < n; i += stride) sum += in[i];
    sdata[tid] = sum;
    __syncthreads();

    // (2) Sequential-addressing tree reduction in shared memory.
    //     Active threads are a contiguous prefix -> no warp divergence,
    //     sdata[tid] and sdata[tid+s] hit different banks -> no conflicts.
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // (3) Final 64->1 within a single warp using shuffles.
    if (tid < 32) {
        float v = sdata[tid] + sdata[tid + 32]; // fold 64 -> 32
        v = warpReduceSum(v);                    // 32 -> 1 via __shfl_down_sync
        if (tid == 0) out[blockIdx.x] = v;       // block partial sum
    }
}

void launchReduce(const float* dIn, float* dPartials, int n, int blocks) {
    // blocks chosen for occupancy; grid-stride load covers all of n.
    reduceSum<<<blocks, BLOCK>>>(dIn, dPartials, n);
    cudaDeviceSynchronize();
    // Stage 2: reduce dPartials (length = blocks) with another launch,
    // e.g. reduceSum<<<1, BLOCK>>>(dPartials, dResult, blocks);
}
```

The mask `0xffffffff` in `__shfl_down_sync` declares all 32 lanes participate; on partial warps you must pass an accurate active mask.

## Performance Notes

- **Memory-bound at the bottom, latency-sensitive at the top.** Reading the input once dominates traffic, so peak performance tracks achievable global-memory bandwidth. The shared-memory tree and barriers are overhead you minimize, not the limiter — unless you launch too few elements per thread.
- **Warp divergence.** Interleaved addressing causes divergent branches *within* warps; sequential addressing eliminates it because the active/idle split aligns to warp boundaries. This is the single biggest correctness-preserving speedup in the classic NVIDIA reduction progression.
- **Bank conflicts.** With sequential addressing, `sdata[tid]` and `sdata[tid+s]` are in different banks (the 32-bank, 4-byte layout), so reads/writes are conflict-free. Interleaved/strided indexing reintroduces conflicts.
- **`__syncthreads()` cost.** Every tree step needs a barrier while threads from different warps share data. Dropping to warp-shuffle for the last 5 steps removes those barriers and the shared-memory round-trips — illustratively a meaningful win on the tail of the reduction.
- **Do more work per thread.** Summing multiple elements during the load (grid-stride) is the highest-leverage optimization: it cuts block count, raises the ratio of useful adds to overhead, and keeps all loaded threads busy. Launching one element per thread wastes half the threads on the very first step.
- **Architecture note.** Warp size 32 and 32 banks are standard across current NVIDIA GPUs; if a future architecture changed warp size, the shuffle/finish constants would need updating. Independent thread scheduling (Volta+) is why explicit sync masks (`__shfl_down_sync` vs. legacy `__shfl_down`) are required.

## Interview Follow-ups

- Walk through why interleaved addressing causes both warp divergence and bank conflicts, and how sequential addressing fixes both.
- Why is floating-point reduction non-deterministic across thread counts, and when does that matter? How would you get a reproducible sum?
- Explain `__shfl_down_sync`: what does the mask do, and why is it required on Volta and later?
- Compare finishing the reduction with shared memory vs. warp shuffles vs. a single `atomicAdd` to a global accumulator — when is each appropriate?
