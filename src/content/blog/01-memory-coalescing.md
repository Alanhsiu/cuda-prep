---
title: "Memory Coalescing: The First Thing Interviewers Probe"
description: "Why coalesced global memory access is the single biggest lever on CUDA kernel throughput — with a before/after kernel that doubles bandwidth."
pubDate: 2026-06-19
author: "CUDA Interview Prep"
tags: ["memory", "global memory", "bandwidth", "fundamentals"]
draft: true
order: 1
---

If a CUDA interviewer asks you to "make this kernel faster," nine times out of ten the first lever to reach for is **memory coalescing**. Most real-world kernels are *memory bound* — the arithmetic is cheap relative to the cost of moving data in and out of global memory. Getting the access pattern right is often the difference between a kernel that runs near peak bandwidth and one that wastes most of the memory bus. This post walks through the GPU memory model, what coalescing actually means at the hardware level, and a concrete before/after example you can talk through under pressure.

## The GPU memory model in 60 seconds

Global memory is the large, off-chip DRAM pool (typically several to tens of GB) that every thread can read and write. It is also the slowest memory the GPU touches — high bandwidth but high latency.

The key hardware fact: **the GPU never reads a single byte or a single 4-byte word from DRAM.** It moves data in fixed-size chunks. The memory controller services requests in **sectors of 32 bytes**, and cache lines (in the L2, and L1 where applicable) are typically **128 bytes** (four sectors). The exact sizes and which caches participate vary by architecture, but the principle is stable across generations: memory traffic is quantized into aligned blocks.

Threads execute in **warps of 32 threads** (this has been 32 on every NVIDIA architecture to date), and the threads in a warp issue their load/store instructions together in lockstep (SIMT). So when a warp executes `float x = a[i];`, the hardware looks at all 32 addresses the threads requested *at once* and figures out the minimum set of memory transactions needed to satisfy them.

## What "coalesced" means

A memory access is **coalesced** when the 32 threads of a warp access a contiguous, aligned region of memory — thread 0 hits address `base + 0`, thread 1 hits `base + 4`, thread 2 hits `base + 8`, and so on for 4-byte elements.

In that ideal case, 32 threads reading 4 bytes each request `32 × 4 = 128` contiguous bytes. If that region is 128-byte aligned, the hardware satisfies the entire warp with a **single 128-byte transaction** (or four 32-byte sectors). Every byte fetched is a byte some thread actually wanted. That is the definition of good bandwidth utilization.

### Why strided and scattered access wastes bandwidth

Now suppose consecutive threads access addresses far apart — say each thread strides by 1024 elements. The 32 requested addresses fall into 32 *different* 128-byte regions. The hardware can't combine them, so it issues many separate transactions. Each transaction still drags in a full 32-byte sector (or more), but the warp only uses 4 of those bytes. The rest is fetched and thrown away.

The math is brutal: in the worst stride case you can fetch **8x more data than you use** for 4-byte elements over 32-byte sectors (4 useful bytes per 32-byte sector), and the achieved bandwidth drops proportionally. Scattered/random access can be even worse because it also defeats caching.

### The role of alignment

Even a contiguous access can be hurt by **misalignment**. If a warp's 128 contiguous bytes straddle a 128-byte boundary, it touches two cache lines and needs an extra transaction. This is why `cudaMalloc` returns suitably aligned pointers and why padding row strides (e.g. via `cudaMallocPitch`) matters for 2D data: you want each row to start on an aligned boundary so per-row warps stay coalesced.

## Before / after: a 2D array, wrong vs right indexing

The classic example is processing a row-major 2D array stored as a flat buffer. The element at row `r`, column `c` of a `width`-wide array lives at index `r * width + c`. The only thing that changes between the two kernels below is which index a thread maps to.

### BEFORE — column-major / strided (uncoalesced)

```cpp
// Each thread handles one column-major element.
// Thread index maps to the ROW, so consecutive threads in a warp
// jump by `width` elements in memory. BAD.
__global__ void scaleStrided(float* data, int width, int height, float k) {
    int row = threadIdx.x + blockIdx.x * blockDim.x;  // varies fastest
    if (row < height) {
        for (int col = 0; col < width; ++col) {
            // Within the warp, neighboring threads differ by `width` here,
            // so addresses are `width * 4` bytes apart -> many transactions.
            int idx = row * width + col;
            data[idx] *= k;
        }
    }
}
```

Consecutive threads (row, row+1, row+2, ...) access `data[row*width + col]`, which are `width` elements apart. For any non-trivial `width` the warp scatters across many cache lines on every iteration.

### AFTER — row-major / consecutive (coalesced)

```cpp
// Map the fast-varying thread index to the COLUMN so consecutive
// threads in a warp hit consecutive addresses. GOOD.
__global__ void scaleCoalesced(float* data, int width, int height, float k) {
    int col = threadIdx.x + blockIdx.x * blockDim.x;  // varies fastest
    int row = blockIdx.y;                              // one row per block in y
    if (col < width && row < height) {
        // Within the warp, neighboring threads differ by 1 element,
        // i.e. 4 bytes apart -> one 128-byte transaction per warp.
        int idx = row * width + col;
        data[idx] *= k;
    }
}
```

Here thread 0 reads `data[row*width + 0]`, thread 1 reads `data[row*width + 1]`, and so on. The warp's 32 reads land in one aligned 128-byte block.

The canonical takeaway to memorize: **`threadIdx.x` should index the fastest-changing (contiguous) dimension of your data.** That single rule prevents most coalescing mistakes.

## Why the speedup happens

The intuition is just transaction counting. A 32-thread warp doing 4-byte loads needs:

- **Coalesced:** ~1 transaction (128 bytes, all useful).
- **Strided:** up to ~32 transactions, each delivering one useful 4-byte word out of a 32-byte sector.

Since memory-bound kernels are limited by how many bytes the bus moves, collapsing 32 transactions into 1 roughly tracks the throughput gain. In practice the improvement is **often ~2–10x depending on the stride** and how much the caches manage to recover for you — these are illustrative ranges, not measured benchmarks, and the real number depends on architecture, data size, and access pattern. The genuine *transpose* problem (where both read and write can't be contiguous at once) is the deeper version of this, usually solved with a shared-memory staging tile, but that's a follow-up topic.

## What interviewers want to hear

- **"It's about transactions, not threads."** A warp of 32 contiguous, aligned accesses is serviced by one (or very few) memory transactions; strided access multiplies that count and wastes the unused bytes in each 32-byte sector.
- **"Map `threadIdx.x` to the contiguous dimension."** Demonstrate you know the index math (`idx = threadIdx.x + blockIdx.x * blockDim.x`) and why the fastest-varying thread index must align with the fastest-varying memory dimension.
- **"Alignment matters too."** Mention 32-byte sectors / 128-byte lines (typical, varies by architecture) and that misaligned or pitched 2D data can cost extra transactions.
- **"Verify, don't guess."** Cite a profiler metric like global memory load/store efficiency or `gld_throughput` in Nsight Compute as how you'd confirm a kernel is actually coalescing.

## Summary

Coalescing is the highest-leverage, lowest-effort optimization in the CUDA toolbox: it usually costs only a rethink of your index mapping, not an algorithm change. Remember that memory moves in aligned 32-byte sectors / ~128-byte lines, that warps of 32 threads issue their accesses together, and that contiguous per-warp access lets the hardware fetch only the bytes you need. Get `threadIdx.x` pointed at the contiguous dimension, keep your data aligned, and confirm with the profiler — and you'll have a clean, confident answer to the first question most CUDA interviewers ask.
