---
title: "Profiling CUDA Kernels with Nsight Compute & Systems"
description: "A conceptual walkthrough of NVIDIA's Nsight tools: when to reach for Systems vs Compute, the key metrics to read, and how to turn them into a bottleneck story."
pubDate: 2026-06-19
author: "CUDA Interview Prep"
tags: ["profiling", "nsight", "performance", "tooling"]
draft: true
order: 5
---

## Why profiling comes first

The single most important habit an interviewer is listening for is this: **measure before you optimize**. It is tempting to look at a kernel, decide it is "probably memory-bound," and start rewriting it. That instinct is usually wrong, and even when it is right, you cannot prove it. Profilers exist so that you replace guessing with evidence. A good answer to "how would you optimize this kernel?" almost always begins with "first I'd profile it to find out where the time actually goes."

NVIDIA ships two complementary tools for this, and knowing which one to reach for — and in what order — is itself a signal of experience.

## The two tools, and when each applies

### Nsight Systems (`nsys`) — find *where* time goes

Nsight Systems is a **system-wide timeline profiler**. It shows you the whole picture: CPU threads, CUDA API calls, kernel executions, memory copies, and how they line up in time across streams. You use it *first*, because the bottleneck is frequently not inside any kernel at all.

Typical things `nsys` reveals:

- **CPU/GPU interaction**: the GPU sitting idle while the CPU prepares the next batch of work, or vice versa.
- **Kernel / memcpy overlap**: whether your copies and compute actually run concurrently, or serialize because everything is on the default stream.
- **Stream concurrency**: are your multiple streams really overlapping, or are implicit synchronizations collapsing them?
- **Gaps and serialization**: dead time on the timeline that points to a missing async path or an accidental `cudaDeviceSynchronize`.
- **API call overhead**: launch latency, oversized numbers of tiny kernels, or expensive synchronous memory operations.

Conceptually you capture a trace like this:

```bash
# Capture a system-wide timeline of the whole application
nsys profile -o report ./app
```

You then open `report.nsys-rep` in the GUI and read the timeline. The goal of this step is narrow: **identify the hottest kernel (or the biggest gap)**. That single finding tells you where to point the heavier tool.

### Nsight Compute (`ncu`) — find *why* a kernel is slow

Nsight Compute is a **per-kernel deep dive**. Once `nsys` has told you which kernel dominates, `ncu` collects hardware performance counters for that kernel and explains its behavior: occupancy, memory throughput, SM utilization, warp stall reasons, and a roofline analysis.

```bash
# Deep-dive a specific kernel with the full metric set
ncu --set full -k myKernel ./app
```

Two caveats worth saying out loud in an interview: `ncu` **serializes kernels and adds significant overhead** (it may replay a kernel multiple times to gather all counters), so its wall-clock numbers are not representative of real runtime — that is what `nsys` is for. And the `--set full` collection is thorough but slow; you often start with a lighter set and expand.

### A note on the legacy tools

If you have seen `nvprof` and the Visual Profiler (`nvvp`) in older material: they are **legacy and effectively deprecated**, replaced by the Nsight suite. They do not support newer architectures. Mentioning that you know the modern tooling is a small but real credibility marker.

## The metrics that matter, conceptually

You do not need to memorize counter names, but you should understand what each one tells you:

- **Achieved occupancy**: the ratio of active warps to the hardware maximum. Low occupancy can mean too few warps to hide latency — but high occupancy is *not* a goal in itself, only a means to hide stalls.
- **Memory (DRAM) throughput**: how close you are to peak DRAM bandwidth. If you're near peak, you are **memory-bound** and need to move less data or reuse it better.
- **Compute (SM) throughput**: how busy the arithmetic pipes are. Near peak here means **compute-bound**, and the fix is doing less math or using cheaper instructions.
- **The roofline / arithmetic intensity**: arithmetic intensity is FLOPs per byte of memory traffic. Plotted on a roofline chart, a kernel sits either under the sloped (bandwidth) roof or under the flat (compute) roof. Where the dot lands tells you which ceiling you are hitting and therefore what to attack.
- **Warp stall reasons**: *why* warps aren't issuing. The classic one is **long scoreboard**, meaning warps are waiting on outstanding memory loads — a strong memory-latency signal. Other reasons point at barriers, instruction fetch, or execution dependencies.
- **Branch efficiency**: how much warp divergence you have. Low efficiency means threads in a warp take different paths and the hardware serializes them.
- **Achieved vs. theoretical bandwidth**: the gap between what you got and the hardware ceiling — often explained by uncoalesced or strided access patterns.

A useful third bottleneck category beyond memory- and compute-bound is **latency-bound**: neither the memory nor the compute pipes are saturated, but there aren't enough warps in flight to hide latency. That points toward occupancy or instruction-level parallelism, not bandwidth.

## Annotating the timeline with NVTX

Raw timelines can be hard to read. **NVTX ranges** let you tag regions of your code ("preprocess", "inference", "postprocess") so they appear as labeled bands in the `nsys` timeline. This makes it far easier to map a slow stretch back to a phase of your program, and it costs almost nothing to add.

## How to answer "how would you optimize this kernel?" in an interview

Give a crisp, ordered process:

1. **Measure** — run `nsys` on the whole app to find where time goes and which kernel dominates.
2. **Classify the bottleneck** — drill into that kernel with `ncu` and read the roofline plus throughput counters: is it memory-bound, compute-bound, or latency-bound?
3. **Targeted fix** — apply the change that matches the class: improve coalescing / use shared memory for memory-bound; reduce or simplify math for compute-bound; raise occupancy or ILP for latency-bound.
4. **Verify** — re-profile and confirm the metric you targeted actually moved, and that overall runtime improved. Iterate.

The structure matters more than any single trick: you are showing that you reason from data, not vibes.

## What interviewers want to hear

- **"I'd profile before optimizing"** — never guess at the bottleneck.
- **"I'd figure out whether it's memory- or compute-bound"** (or latency-bound) — because that decides the entire fix strategy.
- **"`nsys` first to find where time goes, then `ncu` to find why a kernel is slow"** — the right tool order.
- **"I'd re-measure after the change"** — optimization isn't done until the data confirms it.

## Summary

Profiling is a workflow, not a tool: use Nsight Systems to locate the hot spot across the whole timeline, use Nsight Compute to diagnose *why* a specific kernel is slow, read the counters to classify the bottleneck, fix the thing that matches the class, and measure again. Knowing the deprecated `nvprof`/`nvvp` lineage, the meaning of occupancy and the roofline, and stall reasons like long scoreboard lets you talk about performance with precision — which is exactly what the question is testing.
