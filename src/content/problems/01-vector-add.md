---
title: "Vector Addition"
description: "Compute the element-wise sum C[i] = A[i] + B[i] of two vectors on the GPU."
number: 1
difficulty: "Easy"
topic: "Global Memory"
tags: ["global memory", "beginner"]
draft: true
---

## Problem Statement

Given two input vectors `A` and `B`, each of length `n`, compute the output vector `C` where `C[i] = A[i] + B[i]` for every `0 <= i < n`. The vectors live in GPU global memory. Write a CUDA kernel that performs this addition in parallel, plus the host code to launch it.

This is the canonical "hello world" of CUDA. It introduces the thread/block/grid execution model, index computation, boundary handling, and the reality that elementary array operations on the GPU are limited by memory bandwidth, not arithmetic.

## Constraints & Assumptions

- `n` may be any positive integer and is **not** assumed to be a multiple of the block size.
- Inputs are single-precision `float`. The approach is identical for other element types.
- `A`, `B`, and `C` are distinct, non-overlapping device allocations already populated (host-to-device copies done before launch).
- We target a standard NVIDIA GPU: warps of **32 threads** and 4-byte global-memory accesses that the hardware coalesces per warp.
- Goal is correctness for arbitrary `n` and good memory throughput; no in-place aliasing tricks required.

## Hints

<details><summary>Hint 1</summary>

Each thread should compute one (or more) output elements. The global index of a thread is `blockIdx.x * blockDim.x + threadIdx.x`. What happens if that index is `>= n`?

</details>

<details><summary>Hint 2</summary>

When `n` is not a multiple of `blockDim.x`, the last block has threads whose global index runs past the array. Guard the memory access with `if (i < n)` so those threads do nothing.

</details>

<details><summary>Hint 3</summary>

To make one kernel handle any `n` without launching exactly `n` threads, use a **grid-stride loop**: each thread starts at its global index and advances by `gridDim.x * blockDim.x` until it falls off the end. This decouples problem size from grid size and keeps all launched threads busy.

</details>

## Solution Approach

The work is embarrassingly parallel: every output element is independent. The natural mapping is one thread per element.

1. Compute the global thread index `i = blockIdx.x * blockDim.x + threadIdx.x`.
2. Guard with `if (i < n)` so threads in the tail of the last block don't read or write out of bounds.
3. Do the addition `C[i] = A[i] + B[i]`.

A more robust variant uses a **grid-stride loop**. Instead of sizing the grid to cover `n` exactly, we launch a fixed, occupancy-friendly grid and let each thread process multiple elements spaced `stride = gridDim.x * blockDim.x` apart. Benefits: the same launch works for any `n` (including `n` larger than the maximum grid), and you can tune grid size for occupancy rather than for the data.

Because consecutive threads access consecutive addresses (`A[i]`, `A[i+1]`, ...), each warp's 32 accesses fall into contiguous, aligned segments. The hardware **coalesces** these into the minimum number of memory transactions, which is exactly what we want for bandwidth-bound code.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

// Grid-stride kernel: works for any n, any (reasonable) grid size.
__global__ void vectorAdd(const float* __restrict__ A,
                          const float* __restrict__ B,
                          float* __restrict__ C,
                          int n) {
    // Global index of this thread within the whole grid.
    int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    // Total number of threads in the grid; the stride for the loop.
    int stride = gridDim.x * blockDim.x;

    // Each thread handles elements idx, idx+stride, idx+2*stride, ...
    // The (i < n) test doubles as the boundary check for the tail.
    for (int i = idx; i < n; i += stride) {
        C[i] = A[i] + B[i];   // one read from A, one from B, one write to C
    }
}

void launchVectorAdd(const float* dA, const float* dB, float* dC, int n) {
    int threadsPerBlock = 256;                 // 8 warps/block: a safe default
    // Enough blocks to cover n; grid-stride loop tolerates over/undershoot.
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    // Optionally cap blocks for occupancy tuning; grid-stride still covers all n.

    vectorAdd<<<blocks, threadsPerBlock>>>(dA, dB, dC, n);

    // Catches launch-configuration errors (e.g., too many threads/block).
    cudaError_t err = cudaGetLastError();
    // In real code, check `err` and handle failure here.
    (void)err;

    cudaDeviceSynchronize();  // wait for kernel; surfaces async runtime errors
}
```

`__restrict__` promises the pointers don't alias, letting the compiler schedule loads more aggressively. The `if (i < n)` boundary logic is folded into the `for` loop condition.

## Performance Notes

- **Memory-bound, definitively.** Per element the kernel does 2 loads + 1 store (12 bytes of traffic) for a single FLOP. Arithmetic intensity is ~1/12 FLOP/byte, far below the ridge point of any modern GPU, so performance is capped by global-memory bandwidth. Compare achieved GB/s against the device's peak (from `cudaGetDeviceProperties` or a bandwidth microbenchmark) to know how close you are.
- **Coalescing is the whole game.** Consecutive threads touch consecutive `float`s, so each 32-thread warp issues aligned, contiguous transactions — full coalescing. Don't break this by adding per-thread strides or struct-of-arrays-to-array-of-structs reshuffling.
- **Occupancy.** 256 threads/block is a reasonable default; the kernel uses very few registers, so occupancy is rarely the limiter here. Latency hiding comes from having enough concurrent warps to cover memory latency.
- **How to go faster.** You are already near the bandwidth wall, so the main lever is reducing traffic: fuse this with neighboring operations (e.g., do the add and a later scale in one kernel) so intermediate results never round-trip through global memory. Using vectorized loads (`float4`) can also improve effective bandwidth by issuing wider transactions and fewer instructions.

## Interview Follow-ups

- Why is vector add memory-bound, and roughly what arithmetic intensity would it need to become compute-bound on this GPU?
- What exactly goes wrong if you omit the `if (i < n)` / loop-bound check when `n` is not a multiple of the block size?
- How would switching to `float4` vectorized loads/stores change the kernel, and what alignment requirements does that impose?
- Explain memory coalescing for a warp. What access pattern would destroy it here, and what would the performance cost be?
