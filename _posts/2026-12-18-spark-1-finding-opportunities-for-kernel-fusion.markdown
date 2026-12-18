---
title: "Spark 1/7 · Finding Opportunities for Kernel Fusion"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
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
[83m 59s](https://github.com/fanpu/spark-llm-kernels/blob/main/results/paired/hill42.md#time-and-quality)
with the original trainer and 47m 00s with the fastest one. Same model,
same data, 9,375 training steps. Both times include compilation, 100 validations
and saving the checkpoint.

Where would you start looking for those 37 minutes?

## What was the GPU doing?

In a [profile of the compiled PyTorch baseline](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#where-the-time-goes),
standalone matrix multiplies took 39% of GPU time. Across forward and
backward, the SiLU gate in the feed-forward layers took 62 ms, almost
as much as attention at 63 ms.

I [timed three operations](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#roofline-pasar-job-66)
on large arrays. Copying an array, adding two arrays, and computing `a * b + c`
all moved 225 to 230 GB/s. I could estimate how long each took just by counting bytes.

So I went looking for a large array that one GPU function (a *kernel*) wrote
out and the very next kernel read back.

## A 128 MiB intermediate

Just before attention, the model rotates each query and key to encode the
token's position, then rescales each vector with RMSNorm.

```python
q, k = apply_rotary_pos_emb(q, k, cos, sin)
q = self.q_norm(q)
k = self.k_norm(k)
```

You can't tell from these three lines how many trips to memory this takes.
In the first layer, `torch.compile` already combined the operations.
In the [other seven](https://github.com/fanpu/spark-llm-kernels/blob/main/results/compiled_kernels/forward_output_code.py#L1918-L1937),
the first kernel computed the rotated query and its normalization factor.
A second kernel read the rotated query back to finish scaling it. The same
thing happened for the key.

Each batch has 64 sequences of 1,024 tokens. The query for each token has
eight heads of 64 numbers. At four bytes per number (FP32), one query tensor
occupies **128 MiB**. One write and one read for both queries and keys
across seven layers adds up to 3.5 GiB per forward pass.

At 228 GB/s, that's **16.5 ms**.
Backward passes a gradient of the same size between two more kernels.
That brings our estimate to 33 ms per step, assuming no cache hits.

## Keep the rotated values in the kernel

Combining rotation and normalization in one function (*kernel fusion*) lets
us finish scaling a row in registers, the GPU's local working storage.
Here's the [Triton code](https://github.com/fanpu/spark-llm-kernels/blob/main/training/fast_ops.py#L362-L378),
simplified to show one row. The input `rotated_half` swaps the two
halves of `x` and negates the new first half.

```python
r = x * cos + rotated_half * sin
inv_rms = tl.math.rsqrt(tl.sum(r * r, axis=0) / 64 + eps)
y = weight * (r * inv_rms)
tl.store(out + offsets, y.to(tl.bfloat16))
tl.store(saved_inv_rms, inv_rms)
```

The trick is the missing store for `r`. We save one normalization factor per
head per token and reconstruct the rotation from the input during backward.
We also fuse the two backward operations so the intermediate gradient never
has to make that trip either.

## Did the estimate hold up?

We timed 200 steps after 20 warmups. Fusing both passes brought the
[average step time](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_rotary_qknorm.md#timing-in-the-model-job-145)
down from 493.79 to 457.32 ms. That's **36.5 ms**, or about
5m 42s over 9,375 steps if the saving holds.

Why time the whole step? Swapping in Liger’s faster standalone RMSNorm [left PyTorch
doing extra additions, conversions and gradient reductions](https://github.com/fanpu/spark-llm-kernels/blob/main/WRITEUP.md#why-the-liger-kernels-lost-job-108).

In [Part 2](/blog/2026/spark-2-optimizing-the-mlp/), can we get rid of two 224 MiB arrays that backward still needs?

---

**Part 1** · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
