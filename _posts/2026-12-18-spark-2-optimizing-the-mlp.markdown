---
title: "Spark 2/7 · Optimizing the MLP"
date: 2026-12-18 12:06:00 +0800
published: false
layout: distill
code_theme: slate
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

I expected to save memory by throwing away two large tensors and
recomputing them during backpropagation. What surprised me was the
timing. Across eight layers, we added **16 matrix multiplications** to
the backward pass. In return we skipped 3.5 GiB of reads. The net
cost across all eight gated backward kernels was **0.44 ms**.
Meanwhile, forward got 14 ms faster.

How can that possibly work? Let's follow one token through the
feed-forward network, or MLP, in the transformer I trained on the DGX
Spark.

## Why does a multiplication need 448 MiB of input?

```python
g = self.gate_proj(x)
u = self.up_proj(x)
h = F.silu(g) * u
out = self.down_proj(h)
```

The first two lines each turn a row of 512 numbers into 1,792 numbers.
Each coordinate of `g` controls how much of the corresponding coordinate
of `u` gets through. For example, if `g[0]` is zero, `h[0]` is zero
regardless of `u[0]`. The last line projects the result back to 512
dimensions.

Now stack all 64 × 1,024 tokens in the batch into a matrix. Each of
`g` and `u` takes up 65,536 × 1,792 × 2 bytes, or **224 MiB** in BF16.
The compiler already combined SiLU and the multiply into one GPU kernel.
That kernel still has to read the 448 MiB that the two matrix
multiplications just wrote.

A natural first attempt is to stack the two weight matrices and
compute `[g, u]` with one big matrix multiplication. Timed on its
own, that took 10.24 ms versus 9.83 ms for two. Even if it had been faster,
the gate would still have to read all 448 MiB.

## Compute matching pieces of both matrices

Suppose you're responsible for the first 128 tokens and the first
64 output features. That's a 128 × 64 rectangle, or *tile*, of `h`.
To finish it, you need exactly the same rectangle from each of `g`
and `u`.

Each entry in a rectangle is a dot product with 512 terms. Our
Triton program takes 32 terms at a time. In PyTorch, the arithmetic for this one
tile looks like this, with `Wg` and `Wu` stored in the usual
`nn.Linear` order of output features by input features.

```python
G = torch.zeros(128, 64, device=x.device)
U = torch.zeros_like(G)
for start in range(0, 512, 32):
    cols = slice(start, start + 32)
    a = x[:128, cols].float()
    G += a @ Wg[:64, cols].float().T
    U += a @ Wu[:64, cols].float().T

g_tile = G.bfloat16().float()
u_tile = U.bfloat16().float()
h_tile = F.silu(g_tile) * u_tile
h_tile = h_tile.bfloat16()
```

We load the same `a` once for both products. The real kernel uses
two `tl.dot` calls with BF16 inputs and FP32 running sums. After 16
iterations it can apply the gate before writing anything out. This
last bit of work after a matrix product is called the *epilogue*.

Why round to BF16 and immediately convert back? In the original code,
writing `g` and `u` rounded them to BF16. If we applied SiLU directly
to the FP32 sum we'd be changing the inputs to a nonlinear function.
We can keep the rounding even after we get rid of the store.

## Which values does backward need?

The first version still saved `g` and `u` for backward. To see why,
write SiLU as `g * sigmoid(g)`. Differentiating the product gives two
terms. One comes from `g` and the other from the sigmoid, whose
derivative is `s * (1 - s)`.

```python
# out = h @ Wd.T
dWd = dout.T @ h
dh = dout @ Wd

s = g.sigmoid()
dg = dh * u * s * (1 + g * (1 - s))
du = dh * g * s
```

There are three opportunities hiding in those five lines.

**Consume `dh` immediately.** The down projection's backward pass
produces another 224 MiB matrix. A tile of `dh` is enough to compute
both corresponding tiles of `dg` and `du`. Apply those two lines in
the epilogue and we skip writing and reading `dh`. Together with the
forward change, the first fused MLP implementation saved 41.1 ms per step.

**Share `dout`.** Both matrix products want the incoming gradient
in BF16. In the compiled code, the preceding normalization kernel
already produced that copy, yet a separate kernel converted the FP32
gradient again. One redundant conversion reads 128 MiB and writes
64 MiB. Eight layers cost 1.5 GiB, about 7 ms at 228 GB/s.

Casting before reshaping and computing `dWd` first let the compiler
reuse the same copy. I checked the generated kernel counts.
The number of standalone casts fell from 15 to 7 per step. The two
timing comparisons saved 6.59 and 6.63 ms.

**Rebuild `g` and `u`.** We still need `h` for `dWd`. But we only
need `g` and `u` to differentiate the gate. We can run the same
16-iteration loop again inside the backward kernel, right where we
need the two tiles.

## When does repeating the work pay off?

The whole input `x` occupies 64 MiB and both weight matrices together
occupy 3.5 MiB. From those we can reconstruct 448 MiB. Across eight
layers we avoid writing 3.5 GiB in forward and reading it back in
backward. The actual memory savings depend on how often different
programs reload the same inputs.

{% include spark-gate-traffic.liquid %}

Can we afford the extra arithmetic? At two operations per multiply-add,
the 16 products cost 16 × 2 × 65,536 × 512 × 1,792 ≈ **1.92 trillion
operations**. I timed a standalone BF16 multiplication of this shape at
60 trillion operations per second. That puts the two sides surprisingly
close.

```text
Math    1.92 TFLOP ÷ 60 TFLOP/s ≈ 32 ms
Memory  7 GiB ÷ 228 GB/s        ≈ 33 ms
```

These are estimates. The fused kernel can overlap arithmetic with
memory accesses, and it may run the products at a different speed.

The backward kernel used to do one matrix product, `dout @ Wd`. Now
it does three. I tried keeping its original
64 × 128 output tile, with 64 terms per iteration and three pipeline
stages. In one sweep that took 5.61 ms per call, **slower** than
loading the saved values at 5.06 ms.

{% include figure.liquid
    path="/assets/img/posts/spark/mlp-tiles.webp"
    class="w-100"
    zoomable=true
    num=1
    alt="With 32 terms and four stages, the 64 by 128 tile took 6.17 ms and the 128 by 64 tile took 4.81 ms. Reading saved activations took 5.06 ms."
    caption="Four ways to schedule the same computation. Each point times one backward call in isolation. The dashed line is the original kernel reading saved values."
%}

In these four tests, each program uses four groups of 32 GPU threads,
called *warps*.
Both tile shapes hold 8,192 outputs. The wider one reuses each input row
across more features. The taller one reuses each weight across more
tokens. We can also vary how many terms of `dout @ Wd` we accumulate
at once and how many loop iterations we pipeline to overlap loads with
arithmetic. Those are the two settings on the horizontal axis.

Try swapping the dimensions below. Then change the loop settings
and see which shape wins.

{% include spark-tiles.liquid %}

Going from 64 to 32 terms with an extra pipeline stage made the wider
tile slower and the taller tile faster.
That interaction is why I tried combinations of settings. If I'd
tuned the loop first and kept only the winner, I'd have thrown away
the 32-term, four-stage configuration that got us to 4.81 ms.
This comparison changes both settings together, so we can't credit
either one alone.

## Did the faster kernel make training faster?

{% include figure.liquid
    path="/assets/img/posts/spark/mlp-recompute.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Recomputing reduced forward time from 36.61 to 22.54 ms. Backward went from 37.31 to 37.75 ms."
    caption="Gated MLP time across eight layers, averaged over three profiled steps. Both versions share the BF16 gradient."
%}

Inside the model, backward actually took **0.44 ms longer**. We could
afford that because forward saved **14.07 ms** by skipping the writes.
Peak allocated GPU memory fell from 13.41 to 9.91 GiB, almost exactly
the 3.5 GiB we counted. The two versions produced bitwise identical outputs and
gradients in the kernel tests. In two pairs of 200-step runs, recomputing
saved 12.96 and 13.01 ms per training step.

The three experiments used different starting points, so I measured
all three changes together. Over 200 timed steps after 20 warmups,
training went from **451.4 to
388.7 ms per step**. That's 13.9% less time. A validation pass went
from 2.40 to 1.83 seconds.

What made recomputation worthwhile here was the size of the expansion.
We already had a narrow input, and could rebuild the wide matrices
one tile at a time. For a layer that shrinks its input, I'd redo that
calculation before reaching for the same trick.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · **Part 2** · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
