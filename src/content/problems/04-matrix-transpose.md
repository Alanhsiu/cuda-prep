---
title: "Matrix Transpose"
description: "Transpose a matrix using shared-memory tiling with coalesced reads and writes."
number: 4
difficulty: "Medium"
topic: "Shared Memory"
tags: ["shared memory", "bank conflicts", "transpose"]
draft: true
---

## Problem Statement

Given an `M x N` matrix `A` stored in row-major order, produce its transpose `A^T` (an `N x M` matrix) where `A^T[j][i] = A[i][j]`. Transpose moves no arithmetic — it's pure data movement — which makes it a sharp test of memory-access patterns. A naive transpose has either non-coalesced reads or non-coalesced writes; the goal is to make *both* coalesced using a shared-memory tile, and then to eliminate the shared-memory bank conflicts that the obvious tiling introduces.

## Constraints & Assumptions

- Element type `float`; row-major storage for both input and output.
- We use square tiles of `TILE = 32` (matches warp size and bank count). Code shown handles general `M`, `N` with boundary checks; the core idea is cleanest when dimensions are multiples of `TILE`.
- Standard GPU: **32-thread warps**, **32 shared-memory banks** of 4 bytes.
- Out-of-place transpose (separate input and output buffers).

## Hints

<details><summary>Hint 1</summary>

The naive kernel `out[x*M + y] = in[y*N + x]` makes either the read or the write strided. Within a warp, threads vary in the fastest index; one of the two arrays will be accessed with a large stride, so that side is uncoalesced and slow.

</details>

<details><summary>Hint 2</summary>

Stage a tile through shared memory. **Read** a `TILE x TILE` block from global memory coalesced (consecutive threads read consecutive columns of a row), store it into `tile[ty][tx]`. Then **write** it out transposed, but compute output indices so that the *global write* is also coalesced — read from `tile[tx][ty]` (swapped) while consecutive threads still write consecutive output addresses.

</details>

<details><summary>Hint 3</summary>

Declaring `__shared__ float tile[32][32]` makes the transposed shared access `tile[tx][ty]` hit the *same bank* for all 32 threads in a warp (column access, stride 32 = number of banks) — a 32-way bank conflict. Pad the inner dimension to `tile[32][33]`. The extra column shifts each row into a different bank, so column accesses spread across all 32 banks: conflict-free.

</details>

## Solution Approach

The naive transpose can coalesce reads *or* writes but not both, because transposing inherently swaps the fast and slow indices between input and output. The fix is to decouple the two by routing data through fast on-chip shared memory:

1. **Coalesced load into the tile.** A block owns a `TILE x TILE` region. Map `x = blockIdx.x*TILE + threadIdx.x`, `y = blockIdx.y*TILE + threadIdx.y`. Read `in[y*N + x]` — consecutive `threadIdx.x` read consecutive global columns, so the load is coalesced. Store into `tile[threadIdx.y][threadIdx.x]`.
2. **`__syncthreads()`** so the whole tile is populated before anyone reads it transposed.
3. **Coalesced store from the tile.** Compute *transposed* output coordinates by swapping the block indices: `x = blockIdx.y*TILE + threadIdx.x`, `y = blockIdx.x*TILE + threadIdx.y`. Write `out[y*M + x] = tile[threadIdx.x][threadIdx.y]`. The clever part: consecutive `threadIdx.x` still write consecutive output addresses (coalesced), while the *shared-memory* read `tile[tx][ty]` does the transposing.

Now both global accesses are coalesced. But the shared read `tile[threadIdx.x][threadIdx.y]` is a column access: for fixed `ty`, varying `tx` over a warp steps through `tile[0][ty], tile[1][ty], ...`, which with a `[32][32]` layout all map to the **same bank** (stride 32 == 32 banks) — a 32-way conflict, serializing the access.

**Padding fix:** declare `tile[32][33]`. Row length 33 is coprime-ish to 32 banks, so element `tile[r][c]` lands in bank `(r*33 + c) % 32 = (r + c) % 32`. A column (fixed `c`, varying `r`) now spans all 32 banks — zero conflicts — at the cost of one unused float per row.

## Annotated CUDA Code

```cpp
#include <cuda_runtime.h>

#define TILE 32

// Transpose A (MxN, row-major) into At (NxM, row-major).
__global__ void transpose(const float* __restrict__ in,
                          float* __restrict__ out,
                          int M, int N) {
    // +1 padding on the inner dim removes shared-memory bank conflicts
    // on the transposed (column) read below.
    __shared__ float tile[TILE][TILE + 1];

    // --- Coalesced READ from global memory ---
    int x = blockIdx.x * TILE + threadIdx.x;  // column in input
    int y = blockIdx.y * TILE + threadIdx.y;  // row in input
    if (x < N && y < M)
        // consecutive threadIdx.x -> consecutive in[] addresses: coalesced
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];

    __syncthreads();  // tile fully loaded before transposed reads

    // --- Coalesced WRITE to global memory ---
    // Swap block indices so the OUTPUT access is contiguous per warp.
    x = blockIdx.y * TILE + threadIdx.x;      // column in output (= input row)
    y = blockIdx.x * TILE + threadIdx.y;      // row in output (= input col)
    if (x < M && y < N)
        // tile[threadIdx.x][threadIdx.y] is the transposing (column) read;
        // padding makes it conflict-free. out[] write stays coalesced.
        out[y * M + x] = tile[threadIdx.x][threadIdx.y];
}

void launchTranspose(const float* dIn, float* dOut, int M, int N) {
    dim3 block(TILE, TILE);  // 32x32 = 1024 threads
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    transpose<<<grid, block>>>(dIn, dOut, M, N);
    cudaDeviceSynchronize();
}
```

Note the grid is sized over the *input* dimensions (`N` in x, `M` in y); the index swap inside the kernel produces the transposed write layout.

## Performance Notes

- **Memory-bound.** Zero arithmetic, so performance is entirely about achieved global-memory bandwidth. The benchmark is GB/s vs. peak; an ideal transpose approaches a copy kernel's bandwidth.
- **Coalescing both ways is the central goal.** The naive kernel forces one of the two global accesses to be strided by the matrix dimension, scattering each warp's transactions and collapsing bandwidth. Tiling lets both the load and the store be contiguous per warp; the transpose "happens" in shared memory where strided access is cheap.
- **Bank conflicts.** Without padding, the transposed shared read is a pure column access that serializes into 32 sequential accesses (32-way conflict). The `[32][33]` pad shifts each row by one bank so columns hit all 32 banks — illustratively this can recover a large chunk of the bandwidth the conflict was costing.
- **Occupancy.** A 32x32 block is 1024 threads (the max). Shared use is `32*33*4 = 4224` bytes/block — modest. If occupancy is limited, smaller tiles (e.g., 32x8 with each thread handling 4 rows) are a common variant that keeps coalescing while freeing resources.
- **Partition camping / further tuning.** On some architectures, diagonal block reordering reduces DRAM partition contention; this is architecture-dependent and usually a secondary optimization after coalescing and bank conflicts are handled.
- **Architecture note.** TILE = 32 ties the tile to both warp size (32) and bank count (32). On hardware with different parameters those constants would need revisiting.

## Interview Follow-ups

- Why can't a naive transpose coalesce both the read and the write, and how does staging through shared memory break that constraint?
- Explain precisely why `tile[32][32]` causes a 32-way bank conflict on the transposed read and how `[32][33]` eliminates it. Compute the bank of `tile[r][c]` in each case.
- The shared tile uses 4 KB/block and the block is 1024 threads. How would you reason about whether occupancy is limiting throughput?
- How would you modify the kernel for an in-place square transpose, and what new hazards appear?
