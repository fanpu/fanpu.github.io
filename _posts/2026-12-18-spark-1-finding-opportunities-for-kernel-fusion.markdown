---
title: "Spark 1/7 · Finding Opportunities for Kernel Fusion"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
code_theme: slate
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "How much time could we save by getting rid of one temporary tensor between rotary embeddings and normalization?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Part 1 of 7*

Training a 35M-parameter transformer on my DGX Spark took
83m 59s with the original trainer and 47m 00s with the fastest one.
Both runs used the same model and data for 9,375 updates and 100
validation passes. The clock includes compilation and saving the
checkpoint. I ran the original trainer twice to get a sense of how much
the results varied. With a common evaluator, the faster run's final
validation loss fell between the two originals.

Where would you start looking for those 37 minutes?

I was surprised by how much time we spent getting queries and keys *ready*
for attention. Rotating and normalizing them took about as long as attention
itself. We could get back **36.5 ms per training step** just by changing
how those operations passed data to each other.

{% include figure.liquid
    path="/assets/img/posts/spark/step-profile.webp"
    class="w-100"
    zoomable=true
    num=1
    alt="Standalone matrix multiplies took 195.9 ms, rotary and query/key normalization 64.4 ms, attention 63.2 ms and the SiLU gate 62.4 ms."
    caption="I grouped the kernels by operation and added forward and backward time. The blue bar includes rotation, normalization and scaling of both queries and keys."
%}

## What did PyTorch actually run?

Here are the three lines we're going to optimize. Each attention head gets
a 64-dimensional query and key for each token. The first line rotates
pairs of coordinates by an angle that depends on the token's position.
The next two apply RMSNorm, which divides each vector by its root mean
square and applies a learned scale to each coordinate.

```python
q, k = apply_rotary_pos_emb(q, k, cos, sin)
q = self.q_norm(q)
k = self.k_norm(k)
```

A *kernel* is a function the GPU runs in parallel over many pieces of
data. PyTorch's compiler can combine several operations into one kernel.
This is called *fusion*. So how do I tell whether there's any work left
for me to do?

I opened the Python that `torch.compile` generated and searched for
the tensor shape `(64, 8, 1024, 64)`. Here's one query,
with the long kernel names shortened and launch arguments omitted.

```text
rotate_and_reduce(..., buf46, buf49)
scale_and_cast(weight, buf46, buf49, buf52)
```

Follow `buf46`. The first kernel writes the rotated query there. It also
computes the reciprocal RMS of each row and writes it into `buf49`.
The second reads both buffers, scales the row by its reciprocal RMS
and the learned weights, then writes the final BF16 query into `buf52`.
Registers are the GPU threads' local working storage. The next kernel
can't read them, so the first kernel has to write its results to a
buffer they can both access.

What caught my eye was the size difference. For every 64 numbers in
`buf46`, there's just **one** in `buf49`. By the time the first kernel
knows that one number, it has already seen everything the second kernel
needs. Could it finish the job while the row is still on the GPU chip?

{% include spark-handoff.liquid %}

## Is it worth writing a kernel?

The GPU profile puts an upper limit of about 64 ms on what we'd gain by eliminating
these operations altogether. We still have to do the math. Let's price
just the trip through `buf46`.

The rotated query uses FP32 (four bytes per value) even though the
final query uses BF16 (two bytes per value).
Multiply 64 sequences by 8 heads, 1,024 tokens, 64 coordinates and
4 bytes per coordinate. That's **128 MiB**. Count one write and one
read, double it for the key, then multiply by seven. The compiler
already fused the first of the eight layers.

```text
128 MiB × 2 × 2 × 7 = 3.5 GiB
```

On this Spark, I timed `a.clone()`, `a + b` and `a * b + c` on large
arrays. All three moved 225 to 230 GB/s. Dividing 3.5 GiB by 228 GB/s gives
16.5 ms. In backward, two kernels exchange an equally large gradient.
Try halving the batch size below while keeping the sequence length fixed.

{% include spark-traffic.liquid %}

This estimate assumes every byte goes to device memory. A read can hit
the cache, and the new kernel may read some inputs again. Even half of 33 ms would be worth
more than two minutes over the full training run.

## How to keep a row local

Consider the first pair of coordinates, `x[0]` and `x[32]`. Rotating
them gives `c*x[0] - s*x[32]` and `s*x[0] + c*x[32]`, where `c` and
`s` are the cosine and sine of the angle. Swap the two halves of `x`
and negate the new first half, and you can do all 32 pairs at once.

{% include spark-rotation.liquid %}

Notice that rotation preserves the sum of squares. In exact arithmetic
we could compute the RMS before rotating. In floating point the order
can change the answer, so I kept the original order.

I wrote the kernel in Triton, which lets us program the GPU in Python.
A Triton *program* is one instance of a kernel working on a block of
data. Our tuned forward program handles 32 tokens and all eight heads,
for both queries and keys.

Here's the arithmetic for one row. Think of `x`, `rotated_half` and
`weight` as vectors of length 64. The function `rsqrt` takes the
reciprocal of the square root. Multiplying by that number divides
each coordinate by the RMS, with a small `eps` for stability.

```python
r = x * cos + rotated_half * sin
mean_sq = tl.sum(r * r, axis=0) / 64
inv_rms = tl.math.rsqrt(mean_sq + eps)
y = weight * (r * inv_rms)
tl.store(out + offsets, y.to(tl.bfloat16))
tl.store(saved_inv_rms, inv_rms)
```

The important line is the one that's missing. There's no `tl.store`
for `r`. The program can keep it in registers until the sum across the
row finishes.

## What do we keep for backward?

PyTorch's generated forward pass kept `buf46` around for backward. Our
custom backward function registers with PyTorch autograd and saves the original queries and keys,
the sine and cosine tables, the learned weights and the reciprocal RMS
values. To recover `r`, we just rotate the input again.

Call the normalized row `n` and the gradient arriving from attention
`dy`. Here's the derivative for one row, where `rotate_half` does the
same signed swap as above.

```python
n = r * inv_rms
v = dy * weight
dr = inv_rms * (v - n * (v * n).mean())
dx = dr * cos - rotate_half(dr) * sin
```

If the denominator were constant, the derivative would just be
`inv_rms * v`. But changing one coordinate changes the denominator
for every coordinate. That's where the row average comes from. The
last line rotates the gradient back by the opposite angle. Once again
one program can do both operations, so `dr` never needs its own buffer.
The learned weight gets a contribution of `dy * n` from each row, which
we sum across rows.

## What did we actually save?

With the same loss kernel in both runs, the training step fell from
**493.79 to 457.32 ms** over 200 timed steps after 20 warmups. That's 36.5 ms, close to our
rough estimate. The timing covers the whole implementation change.
We'd need hardware counters to tell how many bytes reached device memory.
At 9,375 steps the measured saving works out to about 5m 42s.

## Why did the compiled kernel use double precision?

The clue was `eps`. Running directly in Python, Triton received that
single number in FP32. Under `torch.compile` the same Python
float arrived as FP64. That promoted the addition, reciprocal square
root and scaling to double precision.

{% include figure.liquid
    path="/assets/img/posts/spark/rotary-precision.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Casting epsilon alone cut forward time from 13.44 to 10.97 ms. With a shared table and fixed launch settings, forward took 9.63 ms and backward took 14.23 ms."
    caption="Each point sums eight rotary calls per pass, averaged over three profiled steps. The middle version changes only the precision of epsilon."
%}

Writing `eps.to(tl.float32)` saved 2.47 ms in forward. The last
version also shared one sine and cosine table across all 64 sequences
and fixed the number of tokens and threads per program. The combined
changes saved 5.13 and 5.23 ms per training step in two comparisons. Timing
the kernel only in eager mode would have missed the precision issue
entirely.

In [Part 2](/blog/2026/spark-2-optimizing-the-mlp/), we'll try the same
trick on two 224 MiB tensors. This time, getting them back in backward
costs two matrix multiplications per layer.

---

**Part 1** · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
