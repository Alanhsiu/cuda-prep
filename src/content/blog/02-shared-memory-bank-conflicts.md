---
title: "Shared Memory & Bank Conflicts: Making On-Chip Memory Fast"
description: "How shared memory banks work, how bank conflicts silently halve your throughput, and the padding trick that fixes them — with a tiled example."
pubDate: 2026-06-19
author: "CUDA Interview Prep"
tags: ["shared memory", "bank conflicts", "tiling", "optimization"]
draft: true
order: 2
---

Shared memory is the single most important tool in a CUDA programmer's optimization toolkit, and bank conflicts are the most common way to throw away its benefits without realizing it. If you can explain how the 32-bank model works and reproduce the classic `[32][33]` padding trick from memory, you will sound like someone who has actually profiled kernels rather than just read about them. This article walks through what shared memory is, exactly how a bank conflict arises, and the canonical transpose example that interviewers love to probe.

## What shared memory actually is

Shared memory is **on-chip** memory that lives inside each streaming multiprocessor (SM). Unlike global memory (DRAM, off-chip, hundreds of cycles of latency), shared memory has latency comparable to an L1 cache hit — roughly 20–30 cycles depending on architecture — and dramatically higher bandwidth. It is **per-block**: every thread block gets its own private allocation, and all threads within that block can read and write it cooperatively. It is **not** visible across blocks.

You declare it with the `__shared__` qualifier:

```cpp
__global__ void kernel(const float* in, float* out) {
    __shared__ float tile[32][32];  // 4 KB, lives on the SM
    // ... cooperatively load, sync, compute ...
}
```

The standard usage pattern is: load a tile of data from global memory into shared memory once, call `__syncthreads()`, then have many threads read it repeatedly. This amortizes the expensive global access and is the foundation of tiled algorithms like matrix multiply, transpose, and stencils.

## The 32-bank model

To deliver high bandwidth, shared memory is physically divided into **32 equally-sized banks** that can be accessed simultaneously. Successive 32-bit (4-byte) words map to successive banks: word 0 → bank 0, word 1 → bank 1, ..., word 31 → bank 31, then word 32 wraps back to bank 0. In general:

```
bank = (byte_address / 4) % 32
```

A warp is 32 threads. The hardware can service all 32 threads' shared-memory requests **in a single transaction if every thread hits a different bank.** That is the ideal case — full parallelism across all 32 banks.

> The number 32 (banks, and bank width of 4 bytes) is architecture-typical and has held across all modern NVIDIA GPUs from Kepler through Hopper/Ada. Older Fermi devices had configurable behavior, and some architectures support an 8-byte bank mode for double-precision access, but for interviews "32 banks, 4 bytes each" is the right baseline.

There are two ways to get a single-transaction access:

1. **All threads hit distinct banks** — fully parallel, no conflict.
2. **All (or several) threads read the *same* word** — the hardware **broadcasts** the value to every requesting thread. This also resolves in one transaction with no conflict.

## How a bank conflict arises

A **bank conflict** occurs when two or more threads *in the same warp* access **different addresses that fall in the same bank**. Because a bank can only serve one address per cycle, these accesses must be **serialized**. If `n` threads of a warp hit distinct addresses in the same bank, you get an **n-way conflict**, and the access takes `n` transactions instead of one — directly multiplying latency.

Two crucial caveats:

- Conflicts are evaluated **per warp**. Threads in different warps never conflict with each other on the same access; the hardware schedules them separately.
- The broadcast case is the exception: same-bank, **same-address** is free. Same-bank, **different-address** is the conflict.

## The canonical example: tiled transpose

Consider a tiled matrix transpose. A natural first attempt uses a square shared tile:

```cpp
__global__ void transpose_naive(const float* in, float* out, int n) {
    __shared__ float tile[32][32];

    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;

    // Row-wise write: tile[ty][tx]. Within a warp, threadIdx.x varies 0..31,
    // so consecutive threads hit consecutive columns -> 32 distinct banks. Good.
    tile[threadIdx.y][threadIdx.x] = in[y * n + x];

    __syncthreads();

    // Transposed read: we read tile[tx][ty] (column-wise).
    int tx = blockIdx.y * 32 + threadIdx.x;
    int ty = blockIdx.x * 32 + threadIdx.y;
    out[ty * n + tx] = tile[threadIdx.x][threadIdx.y];  // <-- 32-way conflict
}
```

Look at the read `tile[threadIdx.x][threadIdx.y]`. Within a warp, `threadIdx.x` ranges 0..31 while `threadIdx.y` is fixed. So the 32 threads access `tile[0][ty], tile[1][ty], ..., tile[31][ty]` — an entire **column**.

Because the row stride is 32 floats, element `tile[i][ty]` sits at word offset `i * 32 + ty`. Its bank is `(i * 32 + ty) % 32 = ty` for **every** `i`. All 32 threads land in the **same bank** at different addresses — a textbook **32-way conflict**. That read is serialized into 32 transactions.

### The fix: pad to `[32][33]`

```cpp
__global__ void transpose_padded(const float* in, float* out, int n) {
    __shared__ float tile[32][33];  // +1 column of padding

    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;

    tile[threadIdx.y][threadIdx.x] = in[y * n + x];  // still conflict-free

    __syncthreads();

    int tx = blockIdx.y * 32 + threadIdx.x;
    int ty = blockIdx.x * 32 + threadIdx.y;
    out[ty * n + tx] = tile[threadIdx.x][threadIdx.y];  // now conflict-free
}
```

**Why does `+1` work?** With a row width of 33 floats, element `tile[i][ty]` is at word offset `i * 33 + ty`, so its bank is `(i * 33 + ty) % 32 = (i + ty) % 32`. As `i` runs 0..31, the bank index `(i + ty) % 32` takes all 32 distinct values — every thread hits a different bank. The conflict is gone.

The intuition: 33 and 32 are coprime, so stepping by 33 columns walks through all 32 banks before repeating. The padding column is never read or written; it costs a trivial amount of extra shared memory (here, 32 extra floats = 128 bytes) to eliminate a 32x serialization. Profilers report this directly via the `shared_load`/`shared_store` bank-conflict metrics.

## What interviewers want to hear

- **Define a conflict precisely**: two+ threads *in the same warp* hitting *different addresses in the same bank* → serialized into n transactions. Same address = broadcast = free.
- **Know the model cold**: 32 banks, 4 bytes wide, `bank = (word_index) % 32`, one transaction when all 32 threads hit distinct banks (architecture-typical constants).
- **Reproduce the padding fix and justify it with arithmetic**, not hand-waving: `[32][33]` makes the column stride coprime to 32 so a column spans all banks.
- **Mention diagnosis**: you would confirm with Nsight Compute's bank-conflict counters rather than guessing, and weigh padding's small memory cost against the speedup.

## Summary

Shared memory is fast because it is on-chip and split across 32 banks that operate in parallel — but only if a warp spreads its accesses across those banks. Column-major access of a power-of-two-strided tile collapses an entire warp onto one bank, serializing it 32 ways. Padding the inner dimension by one element makes the stride coprime to 32, restoring full bank parallelism for the cost of a few unused bytes. Understanding this single pattern demonstrates that you grasp how the hardware actually moves data — exactly what a CUDA interview is testing.
