---
title: "Occupancy & Warp Divergence: A Practical Reasoning Guide"
description: "What occupancy really means, why 100% isn't the goal, and how warp divergence quietly serializes your threads — a practical guide for interviews."
pubDate: 2026-06-19
author: "CUDA Interview Prep"
tags: ["occupancy", "warp divergence", "scheduling", "optimization"]
draft: true
order: 3
---

Two topics come up in almost every CUDA interview because they reveal whether you actually understand how the hardware schedules work: **occupancy** and **warp divergence**. Both are easy to define and easy to get subtly wrong. This guide gives you the definitions, the nuance interviewers are fishing for, and the mental model to reason about real kernels.

## Part 1 — Occupancy

### What it is

Occupancy is the ratio of **active warps resident on a Streaming Multiprocessor (SM)** to the **maximum number of warps that SM can hold**. It is a measure of how full the SM's scheduler is with work it could potentially run, not a measure of how busy the math units are.

If an SM supports 64 resident warps (a common figure on recent architectures, but architecture-dependent) and your kernel keeps 32 warps resident per SM, you are at 50% occupancy.

The reason occupancy matters at all is **latency hiding**. When one warp stalls — typically waiting on a global memory load that can take hundreds of cycles — the scheduler can switch to another ready warp at zero cost. More resident warps means more candidates to hide that latency behind.

### What limits occupancy

Occupancy is capped by whichever hardware resource runs out first. The SM has a fixed budget of each of the following, and they are shared across all resident blocks:

- **Registers per thread.** Each SM has a register file of fixed size (e.g. 65,536 32-bit registers per SM — architecture-dependent). If each thread uses 64 registers and a block has 256 threads, that block needs 16,384 registers. Divide the file by that and you get the max resident blocks. High register usage is the single most common occupancy limiter.
- **Shared memory per block.** Shared memory is carved from a fixed per-SM pool (often configurable, on the order of tens of KB per SM, architecture-dependent). A kernel that allocates a large `__shared__` tile per block limits how many blocks fit.
- **Block size (threads per block).** Warps are allocated in groups of 32. Odd block sizes waste warp slots; a block of 33 threads still consumes two full warp slots.
- **Hard slot limits.** There is a maximum number of resident blocks per SM and a maximum number of resident warps per SM. Even with infinite registers and shared memory, you cannot exceed these.

The interaction is multiplicative: raising register usage or shared memory allocation reduces resident blocks, which reduces resident warps, which lowers occupancy.

### The nuance interviewers love: higher occupancy is not always better

This is the point that separates candidates who memorized definitions from those who understand the hardware.

Occupancy is a **means**, not an end. Its only job is to provide enough independent work to hide latency. Once you have *enough* latency hiding, additional occupancy buys you nothing.

A kernel can run at full speed at moderate occupancy — say ~50% — if each thread already exposes plenty of **instruction-level parallelism (ILP)**. A thread that issues several independent loads before consuming any of them, or does independent FMAs in flight, hides latency *within* a single warp. Vasily Volkov's well-known work showed kernels hitting peak throughput at low occupancy precisely because of ILP.

Worse, chasing 100% occupancy can backfire. The usual lever is cutting registers per thread (via `-maxrregcount` or `__launch_bounds__`). Push it too far and the compiler **spills** registers to local memory (which lives in global memory). Now you have traded a scheduling-slot improvement for extra memory traffic, and the kernel gets slower despite higher occupancy.

### Tools

- The **CUDA Occupancy Calculator** (historically a spreadsheet, now exposed through `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and the Nsight tools) tells you the theoretical occupancy for a given register/shared-memory/block-size combination.
- `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` lets you hint the compiler so it budgets registers to hit a target occupancy without you hand-tuning `-maxrregcount`.

## Part 2 — Warp Divergence

### SIMT and lockstep execution

A warp is 32 threads that execute under a single instruction stream — this is the **SIMT** (Single Instruction, Multiple Thread) model. All 32 threads share one program counter (conceptually; see the Volta note below) and execute in lockstep.

That works perfectly until threads in the same warp need to do different things. When a `if`/`else` branches on a per-thread condition, the warp must execute **both** paths. During the `if` path, threads that took the `else` are masked off (idle); during the `else` path, the others are masked off. The two paths run **serially**. This is warp divergence, and it directly reduces *warp execution efficiency*.

### A divergent example

Here, even and odd threads take different paths, so every warp splits and serializes:

```cpp
// Divergent: threads within a warp take different branches.
__global__ void divergent(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (threadIdx.x % 2 == 0) {
        out[i] = sqrtf(in[i]);   // half the warp active
    } else {
        out[i] = in[i] * in[i];  // other half active, runs after
    }
}
```

Every warp contains both even and odd lanes, so every warp pays for both branches.

### Aligning branches to warp boundaries

If the branch condition is constant across each warp, no warp ever splits. Branch on the **warp index** instead of the lane index so that an entire warp takes one path:

```cpp
// Convergent: the branch condition is uniform within each warp.
__global__ void warp_aligned(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int warpId = i / 32;               // same for all 32 lanes of a warp
    if (warpId % 2 == 0) {
        out[i] = sqrtf(in[i]);         // whole warp active
    } else {
        out[i] = in[i] * in[i];        // whole warp active
    }
}
```

This is a teaching example — it changes which element gets which operation, so it is only valid when the work can be reorganized that way (e.g. by sorting or partitioning data so like-work lands in the same warp). The principle is what matters: **make the branch condition uniform across the 32 lanes of a warp.**

### Two things candidates often miss

- **Only intra-warp divergence costs.** If two *different* warps take different branches, that is completely free — they were always going to be scheduled independently. Divergence is only a penalty when it happens *inside* a single warp.
- **Volta+ has independent thread scheduling.** Since Volta, each thread has its own program counter, which fixes certain deadlock and reconvergence hazards and enables finer-grained synchronization. But it does **not** make divergence free — divergent paths within a warp still execute serially. Don't claim Volta "solved" divergence.

## Tying it together: a profiling mindset

Both topics are things you *measure*, not guess at. In Nsight Compute you would look at:

- **Achieved occupancy** — the actual resident-warp ratio at runtime (often lower than theoretical due to tail effects and uneven block scheduling).
- **Warp execution efficiency / branch efficiency** — the fraction of active lanes averaged over executed instructions. Heavy divergence shows up here as efficiency well below 100%.

The reasoning loop: if the kernel is latency-bound and occupancy is low, raise occupancy or ILP; if branch efficiency is low, restructure branches to be warp-uniform. Always confirm the change actually helped — don't optimize a number that isn't the bottleneck.

## What interviewers want to hear

- **Occupancy is a means, not an end.** Its purpose is hiding latency; once latency is hidden, more occupancy adds nothing.
- **A kernel can be fast at ~50% occupancy** if it has enough ILP, and chasing 100% by cutting registers can cause spills that *hurt* performance.
- **Divergence only matters within a warp.** Different warps diverging is free; the fix is making the branch condition uniform across the 32 lanes.
- **Always reason from a profiler.** Cite achieved occupancy and branch/warp-execution efficiency rather than guessing, and remember key constants (warps/SM, register file size, shared memory size) are architecture-dependent.

## Summary

Occupancy tells you how much independent work the SM can keep resident to hide latency — useful, but only up to the point where latency is already hidden. Warp divergence tells you how efficiently the 32 lanes of a warp stay busy through your control flow. Master the nuance — that occupancy is a lever for latency hiding rather than a score to maximize, and that divergence costs only within a warp — and you will answer these questions the way an experienced GPU engineer would.
