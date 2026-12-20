---
title: "Finding Opportunities for Kernel Fusion (Optimizing LLM Training on DGX Spark Part 1)"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
code_theme: slate
toc: true
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "How we tracked down a 128 MiB tensor between two kernels."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

{% include spark-contents.liquid %}

{% include spark-investigation/style.liquid %}

The first two layers of our transformer ran the same three lines
of PyTorch on tensors of the same shape. In the first layer, the GPU
launched one kernel. In the second, it launched four.

The difference led us to a 128 MiB tensor that one kernel wrote
and a later kernel read back. Changing how we handled that
tensor and its counterparts across the model helped cut **7.4% off
each training step** on our DGX Spark.

## Why these three lines?

Our model has 35 million parameters and eight transformer layers.
Before attention, each layer prepares its queries and keys like this,
with the variable names shortened.

```python
q, k = apply_rotary_pos_emb(q, k, cos, sin)
q = self.q_norm(q)
k = self.k_norm(k)
```

Each query is a row of 64 numbers. The first line encodes the
token's position by rotating 32 pairs of coordinates. The second
line normalizes the row by its root mean square, then multiplies
each coordinate by a learned weight. The third does the same for
the keys.

We profiled three training steps. Across all eight layers, these
lines and their gradients took **64.4 ms** of GPU time per step.
Attention itself took **63.2 ms**.

{% include figure.liquid
    path="/assets/img/posts/spark/step-profile.webp"
    class="w-100"
    zoomable=true
    num=1
    alt="Matrix multiplications took 195.9 ms, preparing queries and keys took 64.4 ms and attention took 63.2 ms."
    caption="Mean GPU time per step, including forward and backward. The blue bar covers the three lines above."
%}

Why investigate the blue bar when matrix multiplications took
three times as long? We had a specific reason to suspect wasted
work. The first line produces a new `q`. The next line uses it
immediately. If the GPU could finish both operations while it
still had the row at hand, how much data could we avoid moving?

## What did the GPU actually run?

A *kernel* is a function that runs on the GPU. PyTorch's compiler
can combine several operations into a single kernel, a technique
called *fusion*. That makes it hard to tell from the Python alone
whether a value ever gets written to GPU memory.

Here are two moments from the same training step in NVIDIA Nsight
Systems. Each numbered block is one kernel preparing the queries
and keys. Its width shows how long the kernel ran.

{% include spark-investigation/timeline.liquid %}

Layer 1 took 1.93 ms to prepare the inputs. Layer 2 took 3.81 ms.
Across [ten recorded steps](/assets/img/posts/spark/investigation/profile.csv),
layer 1 always used one kernel and layers 2 through 8 always used
four. We don't know why the compiler treated layer 1 differently.
But we now knew a single kernel could handle these shapes.

The timeline still left a question open. Did the first two kernels
finish the query and the next two finish the key?

## Following one query

We can answer that question in the code PyTorch generated.
We recompiled the same source with tracing enabled and opened
the log in `tlparse`, a viewer for PyTorch compilation reports. Its forward `inductor_output_code` file lists
the calls in execution order. A useful place to start is
the second call to FlashAttention. We know its first argument must
be the query.

In the bottom row below, that argument is `buf52`. Tracing it
upward leads to call 3, which reads two buffers produced by call 1.
The compiler output and the Nsight timeline come from separate runs.
We matched the calls by their operations and order around attention.
The numeric suffixes on kernel names can change between runs.

{% include spark-investigation/calls.liquid %}

So the query travels through **1 and 3**, and the key through
**2 and 4**. What passed between calls 1 and 3? The two allocations
just above call 1 give us the first clue.

{% include spark-investigation/shapes.liquid %}

Both tensors hold 64 sequences × 8 heads × 1,024 tokens, or 524,288
rows. The blue tensor holds 64 values per row. At four bytes per
32-bit float (FP32), that comes to **128 MiB**. The orange tensor holds
just one value per row, or **2 MiB**.

The shapes tell us how much memory the buffers occupy. To find out
what they contain, we followed the arguments into the
[generated kernel definitions](/assets/img/posts/spark/investigation/compiler.txt).
Here are the relevant lines with addresses shortened and a cache hint omitted.

```python
# Kernel 1, lines 1122–1124
tmp36 = libdevice.rsqrt(tmp35)
tl.store(out_ptr0 + ..., tmp27, None)
tl.store(out_ptr2 + ..., tmp36, None)

# Kernel 3, lines 1205–1207
tmp1 = tl.load(in_ptr1 + ..., None)
tmp2 = tl.load(in_ptr2 + ..., None)
tmp3 = tmp1 * tmp2
```

The names change between kernels. In the first call, `buf46` is
the third argument, `out_ptr0`. In the third call, it is the second
argument, `in_ptr1`. The first `store` writes the rotated query
and the first `load` reads it back. The other pair passes `buf49`,
the reciprocal root mean square computed by `rsqrt`.

**Kernel 1 had already done most of the normalization.** To get
that one number, it had squared and summed all 64 coordinates.
It then wrote the whole row to memory so kernel 3 could multiply
it by the number it had just computed.

## Is the exchange worth eliminating?

The query accounts for one 128 MiB write and one 128 MiB read.
The key costs the same again. Across the seven affected layers,
that gives us **3.5 GiB per forward pass** just to pass rotated
values between kernels.

For scale, we measured about 228 GB/s when moving data through
large arrays on the Spark. At that rate, transferring 3.5 GiB
takes about **16.5 ms**. This is a rough estimate of the cost of
those transfers. Some reads may hit the cache, and the GPU can
overlap arithmetic with memory access.

There was one complication. Finishing the normalization inside
kernel 1 would eliminate the read. Could we also eliminate the write?

Searching for `buf46` turned up another occurrence on line 2692.
The forward pass returned the rotated query to PyTorch so that
the backward pass could use it much later. We decided to keep
the original 16-bit input and repeat the rotation during backward.

## Checking the prediction

We used Triton, a language for writing GPU kernels in Python,
to rotate and normalize both queries and keys in one kernel. That should turn four launches into one.
Recomputing the rotations should also remove 14 full-size tensors
from the values saved for backward, one query and one key for each
of the seven layers.

<figure class="spark-evidence" id="spark-check">
  <table class="results" aria-label="Two predictions checked in the recorded profiles and compiler output">
    <thead><tr><th>What we counted</th><th>Original</th><th>Fused</th></tr></thead>
    <tbody>
      <tr><td>Layer 2 preparation kernels</td><td>4</td><td>1</td></tr>
      <tr><td>FP32 rotations saved across all layers</td><td>14</td><td>0</td></tr>
    </tbody>
  </table>
  <figcaption>We counted launches in <a href="/assets/img/posts/spark/investigation/layer2.csv">two PyTorch profiles</a> and checked the <a href="/assets/img/posts/spark/investigation/compiler.txt">saved tensors</a>. The profiles used different loss implementations, so we timed the change separately.</figcaption>
</figure>

To measure the effect on training, we used the same loss
implementation in both runs, discarded 20 warmup steps and timed
the next 200. [Mean step time](/assets/img/posts/spark/investigation/benchmarks.txt)
fell from **493.79 to 457.32 ms**. The 36.47 ms saving includes
changes to both passes and the use of lookup tables for sines
and cosines. The 16.5 ms estimate covered only the forward exchange.

The most useful clue was the small buffer. Its contents told us
that the first kernel had already seen the whole row. That gives us
a question to ask the next time two kernels share a large tensor.
**Can the first kernel finish the next operation with the values
it already has?**

[Series overview](/spark-series/)
