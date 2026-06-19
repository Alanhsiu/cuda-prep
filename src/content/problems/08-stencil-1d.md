---
title: "1D Stencil"
description: "Compute a 1D stencil where each output is the sum of a neighborhood of inputs, using shared memory with halo cells."
number: 8
difficulty: "Medium"
topic: "Stencil"
tags: ["stencil", "shared memory", "halo"]
draft: true
---

## Problem Statement

Given an input array `in` of `N` elements and a radius `R`, compute:

```
out[i] = in[i-R] + in[i-(R-1)] + ... + in[i] + ... + in[i+R]
```

That is, each output element is the sum of the `2R+1` input elements centered on it. Elements that reference out-of-bounds indices (near the array ends) are treated as 0 (zero padding). This is the canonical 1D stencil; weighted variants (convolution) just multiply each neighbor by a coefficient.

The point of the problem is **data reuse**: adjacent output elements share most of their input neighbors, so naively re-reading from global memory wastes bandwidth. Shared memory with halo (ghost) cells fixes this.

## Constraints & Assumptions

- `R` is small relative to the block size (e.g. `R` from 1 to a few dozen); `blockDim.x` is typically 128–512.
- Out-of-bounds reads use zero padding. (Alternatives: clamp to edge, or wrap — note which boundary policy you implement.)
- A warp is 32 threads; shared memory has 32 banks. The halo layout below reads coalesced from global memory.
- The shared tile must hold `blockDim.x + 2R` elements; `R` must be small enough that this fits.
- Input and output are distinct buffers (no in-place update, which would create a read-after-write hazard).

## Hints

<details><summary>Hint 1</summary>

A naive kernel has each thread loop over `2R+1` neighbors reading from global memory. Notice that thread `i` and thread `i+1` read almost the same neighbors — every input element is fetched up to `2R+1` times. That redundancy is what to eliminate.

</details>

<details><summary>Hint 2</summary>

Load a tile of `in` into shared memory once, then have all threads in the block read their neighbors from shared memory. The tile must include `R` extra elements on each side (the **halo** / ghost cells) because threads at the block edges need neighbors owned by adjacent blocks.

</details>

<details><summary>Hint 3</summary>

Load order matters: each thread loads its own center element, and the first `R` and last `R` threads (or a strided scheme) additionally load the left and right halos. Then `__syncthreads()` before anyone reads the tile. Guard halo loads against the global array bounds and substitute 0 for out-of-range positions.

</details>

## Solution Approach

1. Allocate a shared tile of size `blockDim.x + 2R`. Conceptually it is indexed `[0 .. blockDim.x + 2R - 1]`, where logical position `R + threadIdx.x` holds this thread's center element.
2. **Load the interior:** each thread copies its center input element into `tile[R + threadIdx.x]`.
3. **Load the halos:** the first `R` threads load the left halo (`R` elements to the left of the block's first element); the last `R` threads load the right halo. For each halo load, if the global index is out of `[0, N)`, store 0.
4. `__syncthreads()` so the whole tile is populated before any reads.
5. **Compute:** each thread sums `tile[localCenter - R .. localCenter + R]` (all from shared memory) and writes `out[globalIdx]`.

Every input element is now read from global memory roughly once instead of `2R+1` times, turning a bandwidth-wasteful kernel into one that reuses on-chip data.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define RADIUS 3
#define BLOCK  256

// 1D stencil: out[i] = sum of in[i-R .. i+R], zero-padded at boundaries.
__global__ void stencil_1d(const float* in, float* out, int N) {
    // Tile holds BLOCK center elements plus RADIUS halo on each side.
    __shared__ float tile[BLOCK + 2 * RADIUS];

    int gid = blockIdx.x * blockDim.x + threadIdx.x; // global index
    int lid = threadIdx.x + RADIUS;                  // local center in tile

    // Load center element (zero if past the end of the array).
    tile[lid] = (gid < N) ? in[gid] : 0.0f;

    // Load halos. First RADIUS threads handle left, last RADIUS handle right.
    if (threadIdx.x < RADIUS) {
        int leftGid  = gid - RADIUS;
        int rightGid = gid + blockDim.x;
        // Left halo, zero-padded out of bounds.
        tile[threadIdx.x] = (leftGid >= 0) ? in[leftGid] : 0.0f;
        // Right halo, zero-padded out of bounds.
        tile[lid + blockDim.x] = (rightGid < N) ? in[rightGid] : 0.0f;
    }

    __syncthreads(); // entire tile (interior + halos) must be ready

    if (gid < N) {
        float sum = 0.0f;
        // All neighbor reads come from fast shared memory.
        for (int off = -RADIUS; off <= RADIUS; ++off) {
            sum += tile[lid + off];
        }
        out[gid] = sum;
    }
}

// Host launch snippet.
void launch_stencil(const float* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    stencil_1d<<<blocks, BLOCK>>>(d_in, d_out, N);
    cudaDeviceSynchronize();
}
```

## Performance Notes

- **Memory-bound.** The arithmetic (`2R` additions per output) is light; performance is governed by global-memory bandwidth. Shared-memory tiling cuts global reads from ~`(2R+1)·N` to ~`N + halo`, which is the main win.
- **Coalescing.** The interior load (`tile[lid] = in[gid]`) is fully coalesced because consecutive threads read consecutive global addresses. Halo loads are few and at block edges, so their imperfect coalescing is negligible.
- **Boundary handling.** Zero padding is shown; clamp-to-edge or periodic wrapping just changes the out-of-bounds substitution. Getting the halo bounds right is the most common bug.
- **Occupancy.** Shared tile size is `(BLOCK + 2R)` floats; large `R` raises shared usage and can reduce the number of resident blocks per SM. Tune `BLOCK` accordingly.
- **Going faster.** Have each thread compute multiple outputs (register blocking) to increase reuse of loaded halos; for convolution-style weights, keep coefficients in constant memory. Read-only data can use `__ldg`/`__restrict__` to hint the read-only cache. Speedups are illustrative; profile to confirm.

## Interview Follow-ups

- Why does the shared-memory version reduce global memory traffic, and by roughly what factor as a function of `R`?
- How would you handle boundary conditions other than zero padding (clamp, periodic), and where in the kernel does that change?
- What happens to shared-memory usage and occupancy as `R` grows large, and how would you mitigate it?
- How would you generalize this to a 2D stencil, and what changes for the halo loading and coalescing?
