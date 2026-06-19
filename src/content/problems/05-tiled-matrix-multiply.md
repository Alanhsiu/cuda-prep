---
title: "Tiled Matrix Multiplication"
description: "Compute C = A * B using shared-memory tiling to maximize data reuse and arithmetic intensity."
number: 5
difficulty: "Hard"
topic: "Memory Hierarchy"
tags: ["matrix multiply", "tiling", "shared memory"]
draft: true
---

## Problem Statement

Compute the matrix product `C = A * B`, where `A` is `M x K`, `B` is `K x N`, and `C` is `M x N`, all row-major `float`. The naive kernel — one thread per output element looping over `K` — is correct but reads each element of `A` and `B` from global memory `O(N)` and `O(M)` times respectively, making it bandwidth-starved. The task is to write a **tiled** kernel that stages sub-blocks of `A` and `B` into shared memory so each loaded value is reused by an entire tile of threads, raising arithmetic intensity enough to become compute-bound.

## Constraints & Assumptions

- Row-major `float` matrices. Square tiles of `TILE = 32`.
- General `M`, `N`, `K` supported via boundary checks; the algorithm is cleanest when all are multiples of `TILE`.
- Standard GPU: **32-thread warps**, **32 shared-memory banks** of 4 bytes.
- This is a teaching kernel. Production GEMM (cuBLAS / CUTLASS) adds register blocking, double buffering, and tensor cores; we focus on the shared-memory tiling idea.

## Hints

<details><summary>Hint 1</summary>

In the naive kernel each thread reads a full row of `A` and a full column of `B` from global memory. Adjacent output threads re-read overlapping data. Count how many times a single element of `A` is fetched across the whole grid — it's proportional to `N`. That redundancy is the bandwidth problem.

</details>

<details><summary>Hint 2</summary>

Split the `K` dimension into chunks of `TILE`. For each chunk, cooperatively load a `TILE x TILE` sub-tile of `A` and of `B` into shared memory (each thread loads one element), then have every thread accumulate the partial dot-product over that tile from shared memory. A value loaded once is reused by all `TILE` threads in its row/column.

</details>

<details><summary>Hint 3</summary>

You need **two** `__syncthreads()` per `K`-tile: one after loading the shared tiles (so all data is present before anyone computes) and one after the inner accumulation loop (so no thread overwrites the shared tiles for the next chunk while others are still reading them). Forgetting either causes a race.

</details>

## Solution Approach

The key metric is **arithmetic intensity** (FLOPs per byte of global traffic). Naive GEMM does `2*K` FLOPs per output element but fetches `2*K` elements (`8*K` bytes... per element, redundantly across threads), giving low intensity — bandwidth-bound. Tiling fixes this by **reuse**: a value brought into shared memory once is consumed `TILE` times.

Algorithm (block computes one `TILE x TILE` tile of `C`):

1. Each block is responsible for output tile `(blockIdx.y, blockIdx.x)`. Thread `(ty, tx)` accumulates one output element `C[row][col]` in a register `acc`.
2. Loop over the `K` dimension in steps of `TILE`. For each step `t`:
   - **Cooperative load:** thread `(ty,tx)` loads `A`'s tile element `As[ty][tx] = A[row][t*TILE + tx]` and `B`'s tile element `Bs[ty][tx] = B[t*TILE + ty][col]`. Each global element is loaded once per block but used `TILE` times.
   - `__syncthreads()` — ensure both shared tiles are fully populated.
   - **Accumulate:** `for k in 0..TILE: acc += As[ty][k] * Bs[k][tx]`. All operands come from fast shared memory.
   - `__syncthreads()` — ensure all threads finished reading before the tiles are overwritten next iteration.
3. Write `acc` to `C[row][col]` (guarded by bounds).

**Why tiling raises the compute-to-memory ratio.** With tile size `T`, each element loaded from global memory into shared memory participates in `T` multiply-adds (it's reused across the tile's rows/columns) before being evicted. So global traffic drops by a factor of ~`T` relative to naive, raising arithmetic intensity from `O(1)` to `O(T)` FLOP/byte. With `T = 32` that's roughly a 32x reduction in global reads of `A` and `B`, pushing the kernel from bandwidth-bound toward compute-bound where the abundant FP throughput can actually be used.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define TILE 32

// C(MxN) = A(MxK) * B(KxN), all row-major.
__global__ void matMulTiled(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;   // output row this thread computes
    int col = blockIdx.x * TILE + tx;   // output col this thread computes

    float acc = 0.0f;                    // accumulator lives in a register

    // Walk across the K dimension one TILE-wide chunk at a time.
    int numTiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; ++t) {
        // --- Cooperative, coalesced load of one tile of A and one of B ---
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;
        // Guard partial tiles at the matrix edges with zeros (safe to MAC).
        As[ty][tx] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();   // (1) tiles fully loaded before any thread reads them

        // --- Accumulate this tile's contribution from shared memory ---
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];   // each loaded value reused TILE times

        __syncthreads();   // (2) all reads done before tiles are overwritten
    }

    if (row < M && col < N)
        C[row * N + col] = acc;            // single global write per output
}

void launchMatMul(const float* dA, const float* dB, float* dC,
                  int M, int N, int K) {
    dim3 block(TILE, TILE);  // 32x32 = 1024 threads, one per output element
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matMulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    cudaDeviceSynchronize();
}
```

Zero-padding partial edge tiles lets the inner loop run unconditionally (the extra `0 * x` terms don't change the result), keeping the hot loop branch-free.

## Performance Notes

- **Compute-bound (that's the point).** Naive GEMM is bandwidth-bound; tiling raises arithmetic intensity by ~`TILE`x so the kernel can saturate FP units instead of the memory bus. Measure GFLOP/s vs. the device's FP32 peak to see how compute-bound you actually got.
- **Data reuse is the mechanism.** Each `A`/`B` element loaded into shared memory feeds `TILE` multiply-adds before eviction, cutting global reads of `A` and `B` by roughly `TILE`x versus naive. Larger tiles mean more reuse and higher intensity, bounded by shared-memory capacity and register pressure.
- **Both global accesses are coalesced.** In the loads, consecutive `tx` read consecutive columns of `A` and of `B` (contiguous addresses), and the final `C` write is contiguous per warp. Tiling preserves coalescing while adding reuse.
- **The two barriers are mandatory.** The first prevents reading a half-loaded tile; the second prevents overwriting a tile other warps still read. Removing either is a classic race-condition bug that produces nondeterministic wrong results.
- **Bank conflicts.** `Bs[k][tx]` (consecutive `tx`, fixed `k`) is a row access spread across banks — conflict-free. `As[ty][k]` is broadcast (same address across a warp's `tx`), which the hardware handles efficiently. A naive transpose-style access pattern would reintroduce conflicts; this layout avoids it, though padding (`[TILE][TILE+1]`) is a common safety measure for other access patterns.
- **Occupancy.** Two 32x32 `float` tiles = 8 KB shared/block, 1024 threads/block. Shared memory and registers may cap how many blocks co-reside per SM; smaller tiles or register blocking trade reuse for occupancy.
- **How to go faster.** Register blocking (each thread computes a small `r x r` micro-tile of `C`, e.g. 4x4) raises reuse further and is the single biggest step toward cuBLAS-level performance. Double buffering overlaps the next tile's loads with the current tile's compute. Production kernels also exploit tensor cores (`wmma`/MMA) for mixed-precision throughput. These are architecture-dependent.

## Interview Follow-ups

- Derive the arithmetic intensity of naive vs. tiled GEMM and explain quantitatively why tiling moves the kernel across the roofline ridge point.
- Why are exactly two `__syncthreads()` needed per K-tile? Describe the bug each one prevents.
- How does increasing the tile size affect reuse, shared-memory usage, and occupancy — and how would you pick a tile size for a given GPU?
- What is register blocking (per-thread micro-tiling), and why does it give a further speedup beyond shared-memory tiling on the way to a cuBLAS-class kernel?
