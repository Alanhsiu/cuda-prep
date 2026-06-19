---
title: "SAXPY (a*X + Y)"
description: "Compute the single-precision update y[i] = a * x[i] + y[i] in parallel on the GPU."
number: 2
difficulty: "Easy"
topic: "Global Memory"
tags: ["global memory", "bandwidth"]
draft: true
---

## Problem Statement

Implement **SAXPY** — "Single-precision A times X Plus Y" — the BLAS Level 1 routine that computes, in place:

```
y[i] = a * x[i] + y[i]   for all 0 <= i < n
```

`a` is a scalar, `x` and `y` are length-`n` vectors. The result overwrites `y`. Write the CUDA kernel and a host launch snippet. The interesting part is not the arithmetic (one fused multiply-add per element) but understanding why this routine is a textbook bandwidth-bound kernel.

## Constraints & Assumptions

- Single precision (`float`); `a` is passed by value.
- `n` is arbitrary and not assumed to be a multiple of the block size.
- `x` and `y` are distinct device allocations; the update to `y` is in place (read-modify-write).
- Standard GPU model: **32-thread warps**, coalesced contiguous global accesses.
- `x` and `y` are already resident in device memory before launch.

## Hints

<details><summary>Hint 1</summary>

The compute per element is trivial: a single multiply-add. Count the bytes moved per element instead, and ask which resource that pressures.

</details>

<details><summary>Hint 2</summary>

`y` is both read and written. So per element the traffic is: read `x`, read `y`, write `y` = 12 bytes for 2 floating-point operations. Compute the arithmetic intensity (FLOP / byte) and compare it to the GPU's compute-to-bandwidth ratio.

</details>

<details><summary>Hint 3</summary>

Use `fmaf(a, x[i], y[i])` (or rely on the compiler to fuse `a*x+y` into an FMA). It won't speed up a memory-bound kernel, but it's the numerically preferable and idiomatic form, and matters once the kernel is fused into something compute-heavier.

</details>

## Solution Approach

SAXPY is, structurally, vector add with a scalar multiply folded in — same parallelism, same memory pattern, one extra constant.

1. Map one element per thread via `i = blockIdx.x * blockDim.x + threadIdx.x`, optionally wrapped in a grid-stride loop so a single launch covers any `n`.
2. Guard with `if (i < n)` (or the loop bound) for the tail of the last block.
3. Compute `y[i] = a * x[i] + y[i]`, ideally as a fused multiply-add.

The key analysis is **arithmetic intensity**. Each element does 2 FLOPs (one multiply, one add — or one FMA counted as 2) and moves 12 bytes (read `x`, read `y`, write `y`). That's ~0.17 FLOP/byte. Modern GPUs have compute-to-bandwidth ratios (the "ridge point" of the roofline) on the order of tens of FLOP/byte, so SAXPY sits deep in the bandwidth-limited region. No amount of arithmetic cleverness helps; only reducing or better-utilizing memory traffic does.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

// In-place SAXPY: y = a*x + y. Grid-stride for arbitrary n.
__global__ void saxpy(int n, float a,
                      const float* __restrict__ x,
                      float* __restrict__ y) {
    int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < n; i += stride) {
        // fmaf = fused multiply-add: one rounding step, idiomatic for SAXPY.
        // Reads x[i] and y[i], writes y[i] -> 12 bytes of traffic per element.
        y[i] = fmaf(a, x[i], y[i]);
    }
}

void launchSaxpy(int n, float a, const float* dx, float* dy) {
    int threadsPerBlock = 256;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;

    // a is passed by value into the kernel (lives in a register / constant bank).
    saxpy<<<blocks, threadsPerBlock>>>(n, a, dx, dy);

    cudaError_t err = cudaGetLastError();  // check launch errors in real code
    (void)err;
    cudaDeviceSynchronize();               // wait + surface async errors
}
```

## Performance Notes

- **Memory-bound.** Arithmetic intensity ~0.17 FLOP/byte places SAXPY firmly on the bandwidth-limited slope of the roofline. The right success metric is **achieved GB/s vs. peak**, not GFLOP/s. Expect to reach a large fraction of peak bandwidth with a clean coalesced implementation.
- **The in-place read-modify-write of `y`** is what makes traffic 12 bytes instead of 8. If a use case allowed writing to a separate output it would still be 12 bytes (read x, read y, write z), so SAXPY is inherently 3 streams of traffic per element.
- **Coalescing.** Consecutive threads read consecutive `x`/`y` elements — fully coalesced, aligned transactions. Preserve this; any reordering of element-to-thread mapping risks scattering accesses and tanking bandwidth.
- **Occupancy / latency hiding.** Register and shared-memory usage are tiny, so the limiter is keeping enough warps in flight to hide memory latency. 128-256 threads/block is typically fine; profile if unsure.
- **How to go faster.** (1) Vectorized loads/stores (`float4`) move 16 bytes per access, cutting instruction count and improving bus utilization. (2) **Kernel fusion** is the biggest win: if SAXPY is one step in a chain, fuse it with adjacent ops so `x`/`y` aren't re-streamed from global memory each step — this raises arithmetic intensity by amortizing the memory traffic over more compute.

## Interview Follow-ups

- Derive SAXPY's arithmetic intensity and use a roofline argument to explain why it can never be compute-bound on a typical GPU.
- Why is achieved memory bandwidth the right benchmark for SAXPY rather than GFLOP/s?
- How would `float4` vectorization change the kernel and the launch parameters, and what alignment must `x`/`y`/`n` satisfy?
- If SAXPY were one stage of a larger pipeline, how would kernel fusion improve performance, and what's the tradeoff in code complexity and register pressure?
