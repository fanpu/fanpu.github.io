---
title: "Spark 2/7 · Optimizing the MLP"
date: 2026-12-18 12:06:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Fusing the gate saved two large reads per layer. Repeating two matrix multiplications let us skip the writes as well."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Part 2 of 7*

Optimizing the feed-forward network in our transformer cut **62.7 ms** from
a 451.4 ms training step on the DGX Spark. One of the changes that made
it faster was doing two matrix multiplications twice.

## Where does the time go?

The multilayer perceptron (MLP) projects each of 65,536 tokens from 512
to 1,792 dimensions twice. One projection gates how much of the other
gets through. The last line takes us back to 512 dimensions.

```python
g = self.gate_proj(x)
u = self.up_proj(x)
h = F.silu(g) * u
out = self.down_proj(h)
```

At two bytes per BF16 value, `g` and `u` occupy **224 MiB each**.
PyTorch fuses the SiLU and multiplication on line three, but that kernel
still reads 448 MiB that the first two lines just wrote.

Could we just concatenate the two weight matrices? [Timed alone](https://github.com/fanpu/spark-llm-kernels/blob/main/WRITEUP.md#d-and-e-merged-matmuls-timed-alone-job-103),
one big multiplication took 10.24 ms per layer versus 9.83 ms for two.
We’d still have to read both results.

## Fuse the gate into the matrix multiplication

A GPU computes a large matrix product in small rectangles called *tiles*.
The [fused kernel](https://github.com/fanpu/spark-llm-kernels/blob/main/training/fast_ops.py#L1282-L1318)
computes matching tiles of `g` and `u`, then immediately multiplies
`silu(g)` by `u`. This last bit of work before writing the result is
called the *epilogue*.

We still round both tiles to BF16 before applying the gate. The first
version wrote them out for backward but skipped the 448 MiB read per layer.
Could we skip the write too?

## What backward needs

Let `dh` be the loss gradient with respect to `h`. Applying the chain rule elementwise gives

```python
dg = dh * u * silu_prime(g)
du = dh * silu(g)
```

Here `silu_prime` is the derivative of SiLU. We need both `g` and `u`,
plus another 224 MiB for `dh`. We get `dh` by multiplying the incoming
gradient by the down projection’s weight matrix.

So we use another epilogue. Compute a tile of `dh`, apply both lines,
then discard it. Together, the fused forward and backward kernels
[saved 41.1 ms per step](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_gated_mlp.md#timing-in-the-model-job-155).

Both the down projection’s weight gradient and the calculation of `dh`
need the incoming gradient in BF16. Letting them reuse [the same conversion](https://github.com/fanpu/spark-llm-kernels/blob/main/results/gated_v2.md#o-one-bf16-copy-of-the-mlps-output-gradient)
saved another 6.6 ms.

## What if we throw both arrays away?

The input is only 512 columns wide. Its BF16 copy occupies 64 MiB,
and the two weight matrices together take 3.5 MiB. Could we reread
these smaller arrays and reconstruct the 448 MiB of `g` and `u`?

Repeating the two projections inside the kernel that computes `dh`
triples its matrix arithmetic. How much longer should it take?

<table class="data-table">
  <thead><tr><th>Across eight layers</th><th>Save</th><th>Recompute</th></tr></thead>
  <tbody>
    <tr><td>Gated forward kernels</td><td>36.62 ms</td><td>22.54 ms</td></tr>
    <tr><td>Gated backward kernels</td><td>37.31 ms</td><td>37.75 ms</td></tr>
    <tr><td>Peak allocation during training</td><td>13.41 GiB</td><td>9.91 GiB</td></tr>
  </tbody>
</table>

Across all eight layers the [retuned backward kernel](https://github.com/fanpu/spark-llm-kernels/blob/main/results/gated_v2.md#p-recompute-the-pre-activations-in-the-gated-backward)
took just 0.44 ms longer. Avoiding the reads appears to have offset most
of the extra arithmetic. Meanwhile, forward stopped writing 3.5 GiB of
activations and got 14 ms faster.

The two versions produced bitwise identical outputs and gradients in the
kernel tests. Recomputing saved 13 ms per step in two trials.

The individual tests used different baselines. In [a single benchmark](https://github.com/fanpu/spark-llm-kernels/blob/main/WRITEUP.md#all-of-it-together-job-174)
with all three changes, training went from **451.4 to 388.7 ms**
per step, and a validation pass went from 2.40 to 1.83 seconds.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · **Part 2** · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
