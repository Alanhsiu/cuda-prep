---
title: "Numerically Stable Softmax"
description: "Compute a numerically stable softmax over each row of a matrix using two reductions (max then sum)."
number: 10
difficulty: "Hard"
topic: "Reductions"
tags: ["softmax", "reduction", "numerical stability"]
draft: true
---

## Problem Statement

Given a matrix `x` of shape `[rows, cols]`, compute the softmax along each row. For a single row `v` of length `C`:

```
softmax(v)[j] = exp(v[j]) / sum_k exp(v[k])
```

Computing this directly overflows: if any `v[j]` is large, `exp(v[j])` becomes `inf`. The **numerically stable** form subtracts the row maximum first:

```
m = max_k v[k]
softmax(v)[j] = exp(v[j] - m) / sum_k exp(v[k] - m)
```

Subtracting `m` leaves the result mathematically identical (the factor `exp(-m)` cancels) but guarantees the largest exponent argument is 0, so `exp` never overflows. The task: compute this for every row efficiently on the GPU.

## Constraints & Assumptions

- One block is assigned per row; `C` (the row length) may exceed `blockDim.x`, so each thread processes multiple columns via a strided loop.
- A warp is 32 threads; shared memory has 32 banks. Reductions use the standard tree + warp-shuffle pattern.
- Two reductions are required per row: a **max** reduction, then a **sum** reduction. They cannot be fused into one because the sum depends on the max.
- Inputs and outputs are `float` (or `half` with `float` accumulation). The subtract-max trick is mandatory for stability.
- An empty row (`C = 0`) is excluded by assumption.

## Hints

<details><summary>Hint 1</summary>

Why subtract the max? `exp(80.0f)` already overflows `float`. Subtracting the row max makes the largest argument exactly 0, so `exp` outputs are in `(0, 1]` — no overflow, and the ratio is unchanged.

</details>

<details><summary>Hint 2</summary>

Map each row to one block. Each thread strides over the row's columns. You need **two passes/reductions**: first reduce to find the row max, broadcast it, then reduce to find the sum of `exp(x - max)`, broadcast that, then each thread divides. Both reductions use the same block-reduction machinery (just with `max` vs `+`).

</details>

<details><summary>Hint 3</summary>

To avoid reading the row from global memory three times (max, sum, normalize), keep the row resident: load it into shared memory or registers once. A common pattern is "online softmax" which fuses the max and sum into a single pass by rescaling the running sum when a new max appears — a good follow-up optimization.

</details>

## Solution Approach

Assign **one block per row**. Within a block:

1. **Pass 1 — row max.** Each thread strides over its columns computing a local max, then the block reduces these to the global row max `m`. Store `m` in shared memory so all threads can read it.
2. **Pass 2 — sum of exponentials.** Each thread strides again, computing `exp(x[j] - m)` and accumulating a local sum; the block reduces to the row total `denom`. Store `denom` in shared memory.
3. **Pass 3 — normalize.** Each thread strides once more, writing `out[j] = exp(x[j] - m) / denom`.

Each block reduction is a tree reduction in shared memory finished with `__shfl_down_sync` within the last warp, then a broadcast (thread 0 writes the scalar to shared, `__syncthreads()`, everyone reads it). The two reductions are sequential because the sum's exponent arguments require the already-known max.

Reusing the same per-thread strided layout for all three passes keeps global reads coalesced. Recomputing `exp(x - m)` in pass 3 trades a little arithmetic for not storing all intermediate exponentials.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

#define BLOCK 256

__inline__ __device__ float warpReduceMax(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}
__inline__ __device__ float warpReduceSum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1)
        v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// One block per row. Numerically stable row-wise softmax.
__global__ void softmax_rows(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * cols;
    float*       yr = out + (size_t)row * cols;

    __shared__ float warpScratch[BLOCK / 32]; // one slot per warp
    __shared__ float shared_val;              // broadcast scalar (max, then sum)

    int tid  = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    // --- Pass 1: row maximum ---
    float localMax = -FLT_MAX;
    for (int j = tid; j < cols; j += blockDim.x)
        localMax = fmaxf(localMax, xr[j]);

    localMax = warpReduceMax(localMax);          // reduce within each warp
    if (lane == 0) warpScratch[wid] = localMax;  // one value per warp
    __syncthreads();
    if (wid == 0) {                              // first warp reduces the warps
        float v = (lane < blockDim.x / 32) ? warpScratch[lane] : -FLT_MAX;
        v = warpReduceMax(v);
        if (lane == 0) shared_val = v;           // broadcast row max
    }
    __syncthreads();
    float m = shared_val;

    // --- Pass 2: sum of exp(x - m) ---
    float localSum = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x)
        localSum += expf(xr[j] - m);

    localSum = warpReduceSum(localSum);
    if (lane == 0) warpScratch[wid] = localSum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < blockDim.x / 32) ? warpScratch[lane] : 0.0f;
        v = warpReduceSum(v);
        if (lane == 0) shared_val = v;           // broadcast denominator
    }
    __syncthreads();
    float denom = shared_val;
    float inv = 1.0f / denom;

    // --- Pass 3: normalize ---
    for (int j = tid; j < cols; j += blockDim.x)
        yr[j] = expf(xr[j] - m) * inv;
}

// Host launch snippet: one block per row.
void launch_softmax(const float* d_x, float* d_out, int rows, int cols) {
    softmax_rows<<<rows, BLOCK>>>(d_x, d_out, rows, cols);
    cudaDeviceSynchronize();
}
```

## Performance Notes

- **Numerical stability is the headline.** Without subtracting the max, `expf` of a large logit overflows to `inf` and the result is `NaN`. The subtract-max form is exact (the `exp(-m)` factor cancels) and overflow-free; the only downside is the extra max reduction.
- **Memory-bound.** `exp` is a few flops per element but the kernel streams the row from global memory; bandwidth dominates for typical sizes. The strided per-thread layout keeps reads **coalesced**.
- **Two reductions are inherent.** The sum depends on the max, so they are sequential. Each is a tree reduction finished with `__shfl_down_sync`; warp-shuffle avoids shared-memory round trips for the final 32 lanes.
- **Row-to-block mapping.** One block per row is simple and parallel across rows. For very short rows it underutilizes the block; for very long rows a single block still works via the strided loop, but a multi-block-per-row scheme (with a second pass to combine) can help.
- **Faster variants.** "Online softmax" / flash-style fusion computes max and sum in a single pass by rescaling the running sum whenever a new max is seen, halving global reads. Caching the row in shared memory avoids re-reading for pass 3. Speedups quoted here are illustrative — profile on the target GPU.

## Interview Follow-ups

- Why is subtracting the maximum necessary, and why does it not change the mathematical result?
- Why do you need two separate reductions, and could you fuse them into a single pass? (Hint: online/flash softmax.)
- How would you handle a row longer than a single block can comfortably process, or a batch of many very short rows?
- The kernel computes `exp(x - m)` twice (pass 2 and pass 3). What are the tradeoffs of recomputing versus storing the intermediate exponentials?
