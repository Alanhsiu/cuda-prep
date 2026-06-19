---
title: "Top 15 CUDA Interview Questions (With Model Answers)"
description: "The fifteen CUDA questions that come up most in GPU engineering interviews, each with a concise, structured model answer you can say out loud."
pubDate: 2026-06-19
author: "CUDA Interview Prep"
tags: ["interview questions", "model answers", "review", "fundamentals"]
draft: true
order: 4
---

## How to use this list

Treat each answer below as a script to rehearse out loud, not just read. The strongest interview answers follow a simple structure: a one-sentence **definition**, a sentence on **why it matters**, and a quick **example** or trade-off. Aim for 20–40 seconds per answer, then stop and let the interviewer pull on whatever thread interests them. Many of these values are architecture-dependent (Volta, Ampere, Hopper, and Blackwell differ), so the credible move is to state the concept first and flag the specifics as "depends on the GPU." Practice these fifteen until they feel boring, then go deeper on the two or three the interviewer keeps probing.

### 1. What is the difference between a thread, warp, block, and grid?

A **thread** is the smallest unit of execution. Threads are grouped into a **block** (a cooperative group that shares memory and can synchronize), and blocks are grouped into a **grid**, which is the whole kernel launch. The hardware schedules threads in **warps** of 32 that execute in lockstep on a streaming multiprocessor (SM). The key practical point: blocks are your software tiling unit and the synchronization scope, while warps are the real hardware execution granularity, so divergence and coalescing are reasoned about per warp.

### 2. What is memory coalescing and why does it matter?

Coalescing is when the 32 threads of a warp access global memory addresses that fall within a small number of aligned cache lines, so the hardware services them with the fewest possible memory transactions. It matters because global memory bandwidth is usually the scarcest resource; a coalesced access can be an order of magnitude faster than a scattered one. The classic example is `data[threadIdx.x]` (consecutive, coalesced) versus a strided or random index (multiple transactions per warp). Practically, you want the thread index to vary the fastest-changing dimension of your array.

### 3. Explain the CUDA memory hierarchy.

From fastest and smallest to slowest and largest: **registers** (per-thread, fastest), **shared memory / L1** (per-block, on-chip, programmer-managed scratchpad), **L2 cache** (device-wide), and **global memory** (off-chip DRAM, large but high-latency). There are also two read-only paths optimized for specific patterns: **constant memory**, which broadcasts efficiently when all threads read the same address, and **texture memory**, which caches with 2D spatial locality and offers interpolation. On many recent architectures shared memory and L1 share the same physical SRAM and can be partitioned. The optimization goal is to move reused data up the hierarchy, typically by staging global data into shared memory.

### 4. What is warp divergence?

A warp executes one instruction across all 32 lanes at once. **Divergence** happens when threads in the same warp take different branches of a conditional, so the hardware must serialize the branches and mask off the inactive lanes, wasting cycles. It only hurts within a warp, so `if (threadIdx.x < 16)` inside a 32-thread warp diverges, but `if (blockIdx.x < N)` does not. The fix is to organize data and conditions so that branch decisions align to warp boundaries, or to replace branches with arithmetic where cheap.

### 5. What is occupancy, and is higher always better?

Occupancy is the ratio of active warps on an SM to the maximum the SM can hold, limited by registers per thread, shared memory per block, and block count. Higher occupancy gives the scheduler more warps to hide memory latency by switching between them. But higher is **not always better**: beyond the point where latency is already hidden, pushing occupancy can force fewer registers per thread and cause spills, slowing the kernel. The right answer is "enough occupancy to hide latency," which you confirm with a profiler rather than assume.

### 6. What are bank conflicts in shared memory and how do you avoid them?

Shared memory is divided into 32 banks; a warp can read one element per bank per cycle. A **bank conflict** occurs when multiple threads in a warp access different addresses in the same bank, forcing serialization. The classic case is a stride that is a multiple of 32, common when columns of a 2D tile map to the same bank. The standard fix is **padding**, e.g. declaring `__shared__ float tile[32][33];` so each row shifts the bank mapping. Note that all threads reading the *same* address is a broadcast, not a conflict.

### 7. How does `__syncthreads()` work, and what are the pitfalls?

`__syncthreads()` is a barrier: every thread in a block must reach it before any thread proceeds, and it also fences shared memory so writes before the barrier are visible after it. It synchronizes only within a block, never across blocks. The dangerous pitfall is calling it inside divergent control flow, because if some threads in the block never reach the barrier the kernel deadlocks or produces undefined behavior. So a `__syncthreads()` must be reached uniformly by all threads in the block, and for finer-grained needs you use warp-level primitives like `__syncwarp()`.

### 8. What is the difference between `__global__`, `__device__`, and `__host__` functions?

`__global__` marks a **kernel**: it runs on the device, is callable from the host with the `<<<grid, block>>>` launch syntax, and must return `void`. `__device__` functions run on the device and are callable only from other device code. `__host__` functions are ordinary CPU functions. You can combine `__host__ __device__` to compile one function for both targets, which is handy for shared math utilities.

### 9. How does a parallel reduction work, and how do you optimize it?

A reduction combines an array into one value (sum, max, etc.) using a tree: each step has threads combine pairs, halving the active count, so a block reduces in log steps. The naive version reads global memory repeatedly and suffers divergence and bank conflicts. Optimizations, in roughly the order they pay off: stage data into shared memory, use sequential addressing to avoid bank conflicts, have each thread add multiple elements during load, and use warp shuffle intrinsics (`__shfl_down_sync`) for the final 32 elements to skip shared memory and barriers entirely. Modern code often reaches for `cub::BlockReduce` or cooperative groups instead of hand-rolling it.

### 10. What is the difference between pinned and pageable host memory?

Pageable memory is ordinary host allocation that the OS may swap; pinned (page-locked) memory, allocated with `cudaMallocHost`, cannot be paged out. Transfers from pinned memory are faster because the GPU's DMA engine can copy directly without the driver first staging through an internal pinned buffer. Pinned memory is also **required** for truly asynchronous copies that overlap with compute. The trade-off is that pinning is a limited resource, and over-allocating it starves the OS and can hurt overall system performance.

### 11. What are CUDA streams, and how do they enable overlap?

A stream is an ordered queue of operations; work within a stream runs in order, but operations in **different** streams can run concurrently. This lets you overlap independent work, most importantly host-device copies with kernel execution, and run independent kernels at the same time. The default (null) stream is synchronizing, so to get overlap you create explicit non-default streams. Overlap also requires the right pieces in place: pinned host memory and async API calls.

### 12. Synchronous vs. async `cudaMemcpy`, and how do you overlap transfer with compute?

`cudaMemcpy` is synchronous: it blocks the host until the copy finishes. `cudaMemcpyAsync` returns immediately and enqueues the copy into a stream, which is the building block for overlap. To overlap transfer and compute you split the data into chunks and pipeline them across multiple streams: while stream A's kernel runs, stream B copies the next chunk, keeping both the DMA engines and the SMs busy. This requires pinned host memory; with pageable memory the "async" copy effectively serializes.

### 13. How do you tell if a kernel is memory-bound or compute-bound?

You compare the kernel's **arithmetic intensity** (FLOPs per byte of memory traffic) against the hardware's ratio of peak FLOP/s to peak bandwidth, which is the **roofline** model. Low intensity means you are on the bandwidth-limited slope (memory-bound); high intensity means you are under the compute ceiling. In practice you let a profiler like Nsight Compute report achieved memory and compute throughput and tell you which is saturated. The diagnosis dictates the fix: memory-bound kernels need better coalescing and reuse, while compute-bound kernels need better instruction efficiency or lower precision.

### 14. What is atomic contention, and how do you reduce it?

An atomic like `atomicAdd` serializes concurrent updates to the same address, so when many threads hammer one location they queue up and throughput collapses. The general strategy is to reduce the number of atomics hitting the same address. Techniques include privatization, where each block accumulates into a local (shared-memory) copy and does a single atomic to global memory at the end, and warp-level aggregation, where a warp combines its contributions before one lane issues the atomic. Spreading updates across many addresses (e.g. per-bin counters) also cuts contention dramatically.

### 15. What is the role of `__restrict__` and `const`, and how do compiler hints help?

Marking pointers `const __restrict__` promises the compiler that they are read-only and non-aliasing, meaning no two pointers reference overlapping memory. With that guarantee the compiler can keep values in registers instead of reloading them, reorder loads, and route reads through the read-only data cache. The effect is purely a hint to enable optimization, not a behavior change, so it is "free" performance when the promise actually holds. The catch is correctness: if pointers do alias and you lie to the compiler, you get undefined behavior.

## Going deeper

These fifteen cover the surface area most interviews scratch, but each one opens into a longer conversation. If an answer here felt thin, drill into the fundamentals piece for the execution and memory model, the performance article for coalescing, occupancy, and roofline analysis, and the hands-on optimization walkthroughs for reductions, streams, and atomics. The goal is not to memorize these answers but to understand them well enough that you can derive them under questioning and reason about the cases this list does not anticipate.
