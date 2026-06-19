---
title: "Dot Product"
description: "Compute the dot product of two vectors by fusing an elementwise multiply with a parallel reduction."
number: 9
difficulty: "Medium"
topic: "Reductions"
tags: ["reduction", "atomics", "shared memory"]
draft: true
---

## Problem Statement

Given two vectors `a` and `b`, each of length `N`, compute their dot product:

```
result = a[0]*b[0] + a[1]*b[1] + ... + a[N-1]*b[N-1]
```

The result is a single scalar. This combines two parallel patterns: an elementwise **map** (`a[i]*b[i]`) and a **reduction** (sum of all products). The interesting part is the reduction — turning N partial products into one number efficiently and without races.

## Constraints & Assumptions

- `N` can be large (millions); the products may be large in magnitude, so prefer accumulating in a type at least as wide as the inputs (float accumulation shown; `double` or Kahan summation if precision matters).
- A warp is 32 threads; shared memory has 32 banks. Warp-level primitives (`__shfl_down_sync`) operate within a 32-lane warp.
- Each block produces a partial sum; the partials are then combined either with a second kernel or a single `atomicAdd` into a global accumulator.
- Floating-point addition is not associative, so the parallel result may differ from a strict left-to-right sum in low-order bits.
- `result` must be zero-initialized before the kernel if using global `atomicAdd`.

## Hints

<details><summary>Hint 1</summary>

Each thread can compute one (or several, via a grid-stride loop) product `a[i]*b[i]` and accumulate them into a per-thread register. Then the block must sum all those per-thread values into one block-level partial sum.

</details>

<details><summary>Hint 2</summary>

Do the block reduction in shared memory: write each thread's partial into `sdata[tid]`, then halve the active range each step (`for (s = blockDim.x/2; s > 0; s >>= 1)`), with `__syncthreads()` between steps. This is the tree reduction. Avoid the divergent `tid % (2*s)` pattern; use the contiguous `tid < s` stride instead.

</details>

<details><summary>Hint 3</summary>

The last 32 elements live within a single warp, so you can finish with `__shfl_down_sync` and skip the `__syncthreads()` barriers for the final steps. Each block then writes its partial sum via `atomicAdd(result, blockSum)` (or to a `partials[blockIdx.x]` array reduced by a second kernel).

</details>

## Solution Approach

1. **Map + grid-stride accumulate.** Each thread loops over the input with a grid-stride loop, accumulating `a[i]*b[i]` into a register `sum`. This keeps every thread busy regardless of how large `N` is and reads `a` and `b` coalesced.
2. **Block reduction in shared memory.** Store each thread's `sum` into shared memory and perform a tree reduction: at each step, threads in the lower half add the value from the upper half. Use `__syncthreads()` between steps and the `tid < s` stride to keep active threads contiguous (less warp divergence, fewer bank conflicts).
3. **Warp-level finish.** Once the active set fits in one warp (≤32), use `__shfl_down_sync` to reduce without barriers and without shared memory round-trips.
4. **Combine blocks.** Thread 0 of each block contributes its block's partial sum to the final result with a single `atomicAdd`. Alternatively, write partials to an array and launch a second reduction kernel — this avoids global atomics entirely and is deterministic in ordering per launch.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define BLOCK 256

// Warp-level reduction using shuffle: sums val across the 32 lanes.
__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val; // lane 0 holds the warp's total
}

// Dot product: per-block partial sum, atomically added to *result.
__global__ void dot_product(const float* a, const float* b,
                            int N, float* result) {
    __shared__ float sdata[BLOCK];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // 1) Map + grid-stride accumulate into a per-thread register.
    float sum = 0.0f;
    for (int i = idx; i < N; i += stride) {
        sum += a[i] * b[i];
    }
    sdata[threadIdx.x] = sum;
    __syncthreads();

    // 2) Tree reduction in shared memory down to one warp (32 elements).
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // 3) Final warp reduced with shuffles (no __syncthreads needed).
    if (threadIdx.x < 32) {
        float v = sdata[threadIdx.x];
        if (blockDim.x >= 64) v += sdata[threadIdx.x + 32];
        v = warpReduceSum(v);
        // 4) One atomic per block into the global result.
        if (threadIdx.x == 0) atomicAdd(result, v);
    }
}

// Host launch snippet.
void launch_dot(const float* d_a, const float* d_b, int N, float* d_result) {
    cudaMemset(d_result, 0, sizeof(float));         // clear accumulator
    int blocks = min((N + BLOCK - 1) / BLOCK, 1024); // grid-stride covers rest
    dot_product<<<blocks, BLOCK>>>(d_a, d_b, N, d_result);
    cudaDeviceSynchronize();
}
```

## Performance Notes

- **Memory-bound.** Two loads and one multiply-add per element means arithmetic intensity is low; bandwidth on reading `a` and `b` dominates. **Coalesced** access (consecutive threads → consecutive addresses) is essential and is what the grid-stride layout provides.
- **Reduction efficiency.** Use the contiguous `tid < s` stride rather than `tid % (2*s) == 0`; the latter causes severe warp divergence and bank conflicts. Finishing the last warp with `__shfl_down_sync` removes barriers and shared-memory traffic for the tail.
- **Atomic contention is minimal.** Only one `atomicAdd` per block reaches global memory, so the global accumulator is not a hotspot. If determinism is required, replace the atomic with a `partials[]` array plus a second reduction kernel (atomic float add ordering is nondeterministic).
- **Occupancy.** Shared usage is `BLOCK` floats; keep it modest. A grid-stride loop lets a smaller grid fully utilize the device while doing more work per thread (better instruction-level parallelism).
- **Precision.** Parallel reduction reorders additions; for large `N` accumulate in `double` or use pairwise/Kahan summation. Any speedup numbers are illustrative — profile on the target GPU.

## Interview Follow-ups

- Why is `tid < s` preferred over `tid % (2*s) == 0` for the reduction stride? What goes wrong with the latter?
- When and why can you drop `__syncthreads()` for the final 32-element portion of the reduction?
- Compare finishing with a global `atomicAdd` versus writing per-block partials and launching a second kernel. What are the tradeoffs in performance and determinism?
- The dot product is memory-bound. What does that imply about the upper bound on achievable performance, and how would you estimate it?
