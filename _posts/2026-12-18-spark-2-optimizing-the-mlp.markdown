---
title: "Optimizing Kernels for LLM Training on DGX Spark, Part 2/7: Optimizing the MLP"
date: 2026-12-18 12:06:00 +0800
published: false
layout: distill
code_theme: slate
toc: true
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Fusing the gate saved two large reads per layer. Repeating two matrix multiplications let us skip the writes as well."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

{% include spark-contents.liquid %}

*From 84 to 47 minutes on the DGX Spark · Part 2 of 7*

I expected to save memory by throwing away two large tensors and
recomputing them during backpropagation. What surprised me was the
timing. Across eight layers, we added **16 matrix multiplications** to
the backward pass. In return we skipped 3.5 GiB of reads. The net
cost across all eight gated backward kernels was **0.44 ms**.
Meanwhile, forward got 14 ms faster.

How can that possibly work? In Part 1, it was easy to justify throwing
away a rotated vector. To get each coordinate back we needed two
multiplications and an addition. Here it takes a dot product with
512 terms to get **one number** back.

This is a specific case of activation recomputation. While training,
we get to choose which intermediate results to keep for calculating
gradients later. In the feed-forward network, or multilayer perceptron
(MLP), that choice also changes which matrix products we can combine.
I'll follow a single token through the layer, then work back up to
the timing for a batch on the DGX Spark.

## Why does a multiplication need 448 MiB of input?

```python
g = self.gate_proj(x)
u = self.up_proj(x)
h = F.silu(g) * u
out = self.down_proj(h)
```

Each token arrives as a row of 512 numbers. The first two lines apply
two different sets of learned weights to the same row. The result is
two vectors, each with 1,792 numbers. The up projection `u` provides
values. The gate projection `g` controls how much of each value gets
through. The last line mixes the 1,792 gated features back down to 512.

For a single feature, the operation on the third line is

$$
h = \underbrace{g\,\sigma(g)}_{\text{SiLU}(g)}\, u,
\qquad \sigma(g) = \frac{1}{1+e^{-g}}.
$$

For example, if the gate is zero and the up projection is 6, the
output of that feature is zero. If the gate is 2, its multiplier is
about 1.76 and the result is about 10.57. The name *gate* might
suggest a number between zero and one. Only the sigmoid part has
that restriction. The extra multiplication by `g` lets this gate
amplify a value and even change its sign.

Now stack all 64 × 1,024 tokens in the batch into a matrix. Each of
`g` and `u` takes up 65,536 × 1,792 × 2 bytes, or **224 MiB** in BF16.
The compiler already combined SiLU and the multiply into one GPU kernel.
That kernel still has to read the 448 MiB that the two matrix
multiplications just wrote.

## What if we just stack the weights?

The first two projections have the same input. If I put all the rows
of the gate weights above all the rows of the up weights, a single
matrix multiplication produces a result with 3,584 columns. The
first 1,792 are `g` and the rest are `u`. Now I can split that result
by taking two views into it. No data needs to move for the split.

I expected the larger multiplication to have an advantage. There
would be one fewer launch, and the implementation might be able to
reuse more of the input. So I timed both layouts with the batch size,
data type and matrix orientations the model actually used.

| Product for one layer | Separate | Stacked |
|---|---:|---:|
| Forward | 4.001 ms | 4.198 ms |
| Input gradient | 2.996 ms | 2.851 ms |
| Weight gradients | 2.836 ms | 3.190 ms |
| Sum of products | 9.833 ms | 10.238 ms |

I timed each product on the GPU and used the median of seven trials
of 20 calls. The separate column adds up the individual products. The
totals use the unrounded measurements. These timings exclude work
around the matrix multiplications, such as
building the stacked weight or adding two input gradients together.
They also exclude the down projection, which is unchanged.

I found the middle row more interesting than the total. Stacking
helped the input gradient, even though it hurt the forward and weight
gradients. We can choose the layout for each of these separately.

There's a more fundamental limit to this idea. Whichever layout wins,
the multiplication still ends by writing 448 MiB of results. The
next operation starts by reading all 448 MiB. To eliminate that read,
we need to change where the gate runs.

## Compute matching pieces of both matrices

Suppose you're responsible for the first 128 tokens and the first
64 output features. That's a 128 × 64 rectangle, or *tile*, of `h`.
To finish it, you need exactly the same rectangle from each of `g`
and `u`.

The kernel still uses stacked weights. At the start of the layer
we concatenate the two weight matrices along their rows and convert
the result to BF16. That takes a copy. In the isolated benchmark,
building that buffer took 0.051 ms per layer. For feature 17, the
kernel reads row 17 for the gate and row 1,809 for the up projection.
That layout lets us work on the two matching features together even
though the two sets of weights live in different halves of the buffer.

### Start with one output coordinate

Imagine there are only four input features, and we can process two
at a time. The input is `[1, 2, 3, 4]`. The gate and up projections
each have their own row of four weights. Select the first two terms
below, then finish the dot products.

{% include spark-products.liquid %}

After the first two terms the running sums are 5 and −2. If we
applied the gate then, we'd get a negative number. Once we finish,
the sums are 2 and 5 and the output is positive. We have to defer
the nonlinear part until we've accumulated every term. We can still
apply it before either sum leaves the program.

### Scale that up to 8,192 outputs

For a single iteration in the real kernel, take a 128 × 32 slice of
the input. Multiply it by a 32 × 64 slice of the transposed gate
weights. That's one contribution to every entry of the 128 × 64
gate tile. Multiply the same input slice by a second 32 × 64 slice
from the up weights. Now we've advanced both running sums.

The following PyTorch spells out the arithmetic for one tile.
`Wg` and `Wu` follow the usual `nn.Linear` convention with output
features in rows and input features in columns. The transpose in
each line puts the 32 matching input features next to each other
in the matrix product.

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

The Python loop is a way to see the indexing. Running it as written
would launch a collection of small operations. In Triton the loop
runs **inside one program**. It loads the slice `a` once per iteration
and feeds it to two `tl.dot` calls with BF16 inputs and FP32 running
sums. After 16 iterations it can apply the gate before writing
anything out. That last bit of work after a matrix product is called
the *epilogue*.

To cover the full output we need 512 groups of 128 tokens and 28
groups of 64 features. That gives us 14,336 programs. Each can finish
its tile without waiting for another program. If we had given different
programs the first and second halves of the 512-term dot product, we'd
need an extra step to put the partial sums together before applying
the gate.

Why round to BF16 and immediately convert back? In the original code,
writing `g` and `u` rounded them to BF16. If we applied SiLU directly
to the FP32 sum we'd be changing the inputs to a nonlinear function.
We can keep the rounding even after we get rid of the store.

For a concrete example, the FP32 number 1.003 rounds to 1.0 in BF16.
Converting back to FP32 gives 1.0. Even if both numbers live in the
same register throughout, the conversion changes which value SiLU
receives. In backward we'll need to reproduce that rounding choice.

### Why stop at the gate?

The down projection produces 512 features. To get even one of those,
we need a sum over **all 1,792** coordinates of `h`. Each of our
programs has just 64 of them. A program can finish its local gate,
but a complete down projection would need contributions from 28
different feature tiles. In this implementation we write `h` and
let a separate matrix multiplication do that work. It also turns
out that backward has a good use for `h`.

## Which values does backward need?

The first fused version still wrote `g` and `u` to memory. We saved
a read in forward by evaluating the gate immediately, but we would
need both tensors again in backward. Let's derive exactly where.

I'll use `dout` to mean the gradient of the loss with respect to
`out`, and the same convention for the other variables. Each output
coordinate is a weighted sum of the entries of `h`. To see how much
one entry of `h` matters, multiply each incoming gradient by the
weight that connected that entry to the corresponding output, then
sum. In matrix form, that's `dh = dout @ Wd`.

For the weight gradient the roles reverse. A weight is shared by all
tokens, so its gradient sums over tokens. For a fixed output feature
and input feature, multiply the 65,536 entries of the corresponding
`dout` column by the matching entries of the `h` column and add them
up. That's one entry of `dWd = dout.T @ h`. This is why we keep `h`.

The rest is elementwise. Write the sigmoid as $$s$$. Its derivative
is $$s(1-s)$$. Applying the product rule gives

$$
\frac{d}{dg}(g s) = s + g s(1-s)
                 = s\left[1 + g(1-s)\right].
$$

Multiplying by `u` and the incoming `dh` gives the derivative for
the gate. For the up projection the multiplier is simply SiLU.

```python
# out = h @ Wd.T
dWd = dout.T @ h
dh = dout @ Wd

s = g.sigmoid()
dg = dh * u * s * (1 + g * (1 - s))
du = dh * g * s
```

Remember the feature that had `g = 0` and `u = 6`? Give it an
incoming `dh` of 1. The sigmoid is 0.5. The output of the gate
was zero, and `du` is zero too. But `dg` is **3**. The gate can
still learn to open. If all we had saved was `h = 0`, we couldn't
tell whether the up projection had been 6 or 600. Those two cases
have very different gradients.

## Where does fusion help in backward?

The multiplication that produces `dh` creates a 224 MiB matrix.
A tile of `dh` is enough to compute the corresponding tiles of `dg`
and `du`. We can finish both derivatives in the epilogue and skip
writing and reading `dh`. As in forward, the kernel rounds `dh` to
BF16 at the point where the original multiplication would have
written its output. It evaluates the derivatives in FP32 and writes
`dg` and `du` in BF16.

This time I wanted **one** result with the two gradients side by
side. Here's why. Both projections read `x`, so both contribute to
its gradient. We could compute the two contributions separately.

```python
dx = dg @ Wg + du @ Wu
```

Or we can place the two gradient tiles next to each other as we
write them, and stack the weights vertically. Then the two terms are
just the first and second halves of one long dot product.

```python
dpre = torch.cat([dg, du], dim=1)
W1 = torch.cat([Wg, Wu], dim=0)
dx = dpre @ W1
```

The first line describes the layout. The kernel writes directly into
the two halves of `dpre`, so there's no extra concatenation of the
gradients. The second line is the weight layout we already constructed
for forward. This also saves us a separate pass to add two 64 MiB
input gradients. The two expressions agree in exact arithmetic.
With BF16 outputs, rounding the two contributions separately and
then adding can give a different answer from rounding one long sum.
We check that change against a higher-precision reference.

The weight gradients can still be computed independently. We use
`dg.T @ x` and `du.T @ x`, taking views of the two halves of `dpre`.
In fact I tried the combined product `dpre.T @ x` first. In the
isolated measurements above it was slower, and splitting it later
saved about 1.5 ms per step in one comparison. That difference was
small enough that I wouldn't count on reproducing it every run.

The first complete implementation took a step from **458.45 to
417.38 ms**. That 41.1 ms includes the forward and backward epilogues
and the combined input and weight gradient products. We hadn't
split the weight gradients yet. We also still saved both projections,
so peak allocation stayed at 13.44 GiB.

## Why did we cast the same gradient twice?

Look at the first two lines of the backward calculation again. Both
matrix products want the incoming gradient `dout` in BF16. In the
compiled code, the preceding normalization kernel already produced
that copy, yet a separate kernel converted the FP32 gradient again.

How much can a cast cost? This gradient is 65,536 rows by 512 columns.
One redundant conversion reads 128 MiB and writes 64 MiB. Once per
layer, that's 1.5 GiB per step, about 7 ms at 228 GB/s.

The two consumers wanted the same values in slightly different
forms. One worked with the batch and sequence dimensions collapsed
into a single row index. The other could work directly with the
incoming shape. Reshaping a contiguous tensor here can be a free
view. I wanted to see whether moving that view changed the compiler's
decision about sharing a cast.

I tried letting the backward kernel accept the unflattened gradient.
I also tried computing the weight gradient first. Then I counted the
calls to the standalone cast kernel and added up their time.

| Change | Calls | Cast time |
|---|---:|---:|
| Original | 15 | 12.24 ms |
| Skip reshape | 7 | 5.74 ms |
| Weight gradient first | 7 | 5.73 ms |
| Both | 7 | 5.63 ms |

Either edit was enough on this compiler. The seven remaining calls
belonged to the attention output projection. The normalization
kernel that supplied the BF16 copy took about 21.6 ms across the
step both before and after, so the missing time hadn't simply moved
there. The two whole-step comparisons with both changes saved
6.59 and 6.63 ms.

## When does repeating the work pay off?

We only use `g` and `u` in backward while differentiating the gate.
What if the program responsible for a tile of `dh` also computed
those same tiles of `g` and `u` from scratch?

The whole input `x` occupies 64 MiB and both weight matrices together
occupy 3.5 MiB. From those we can reconstruct 448 MiB. Across eight
layers we avoid writing 3.5 GiB in forward and reading it back in
backward. That's 7 GiB of transfers for those two tensors alone.
How much device memory traffic we save overall depends on how often
the programs reload the inputs and how many reads hit the cache.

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

These are estimates. Subtracting 32 from 33 would give a misleading
prediction. In the old backward kernel, the GPU could already do
arithmetic while it waited for data. In the new one, that balance
changes. And the two paths share work that we haven't counted here,
like calculating `dh` and writing the gradient tiles.

There's a more useful question for the experiment. How much longer
can we afford to spend in backward? If skipping the stores speeds up
forward by 1.75 ms per layer, backward can get almost 1.75 ms slower
per layer and we still come out ahead. So I'll measure both passes.

## Tuning a kernel that now has three jobs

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
Both tile shapes hold 8,192 outputs. The wider one reuses each input
row across more features. The taller one reuses each weight across
more tokens. Even the size of the intermediate results is worth
counting. One 8,192-element FP32 running sum takes 32 KiB across the
program. The program now has to find room for the reconstructed
gate and up values while it accumulates `dh`. The compiler decides
which values can share storage as their lifetimes end.

The horizontal axis changes two settings. The first is the number
of terms of `dout @ Wd` we accumulate at once. The same 512-term
dot product can take eight iterations of 64 terms or sixteen
iterations of 32 terms. The recomputation of `g` and `u` always uses
the original 32-term loop, matching forward.

The second setting controls pipelining. Imagine you're multiplying
the slices for iteration 3. The GPU can already be fetching the
inputs for iteration 4. More pipeline stages give the compiler more
opportunity to overlap loads with arithmetic. They can also increase
the amount of data it has to keep on hand.

Try swapping the dimensions below. Which combination beats the
5.06 ms it took to load the saved projections?

{% include spark-tiles.liquid %}

Going from 64 to 32 terms with an extra pipeline stage made the wider
tile slower and the taller tile faster.
That interaction is why I tried combinations of settings. If I'd
tuned the loop first and kept only the winner, I'd have thrown away
the 32-term, four-stage configuration that got us to 4.81 ms.
The plot alone can't separate the two changes. In a follow-up I kept
the 128 × 64 tile, 32 terms and four warps fixed. Three pipeline stages
took 5.02 ms, four took 4.83 ms and five took 6.00 ms. A repeat with
four stages took 4.72 ms. The middle setting was worth keeping.
To say exactly why five stages lost, I'd want measurements of how
the GPU used registers and shared memory for each configuration.

## Did the faster kernel make training faster?

{% include figure.liquid
    path="/assets/img/posts/spark/mlp-recompute.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Recomputing reduced forward time from 36.61 to 22.54 ms. Backward went from 37.31 to 37.75 ms."
    caption="Gated MLP time across eight layers, averaged over three profiled steps. Both versions share the BF16 gradient."
%}

In isolation, the tuned backward kernel had beaten the one reading
saved tensors. Inside the compiled model, those eight backward calls
actually took **0.44 ms longer** in total. That's about 0.055 ms per
layer. Forward saved **14.07 ms**, or about 1.76 ms per layer.
We were comfortably within the budget. The 0.44 ms difference is
what we observed over three profiled steps with the new tiling and
pipeline settings. I wouldn't take it as a precise estimate of the
small extra cost on a future run.

What does that 0.44 ms tell us about the price of a matrix product?
Very little on its own. The new kernel does the additional work
*and* skips loading the saved values. The plot measures the net
effect. We can still check whether the arithmetic is plausible.
Across eight layers the three products per layer amount to about
2.89 trillion operations. Dividing by 37.75 ms gives an effective
rate of about 76 trillion operations per second. That's higher than
the 60 I used in the estimate, which came from timing a different,
standalone implementation.

The plot also covers just the gated kernels.
The entire backward phase in that profile went from 264.20 to
262.17 ms. Other kernels can move by a couple of milliseconds too.

I alternated the two versions in the trainer. After discarding 20
warmup steps for each run, I timed 200 steps.

| Training measurement | Save | Recompute |
|---|---:|---:|
| First pair | 401.81 ms | 388.85 ms |
| Second pair | 402.31 ms | 389.30 ms |
| Peak allocation | 13.41 GiB | 9.91 GiB |

So the two step savings were 12.96 and 13.01 ms. Peak allocation
fell by almost exactly 3.5 GiB. That's a nice independent check on
the argument about which tensors survived until backward.

## How do we know we recomputed the right values?

I could check something stronger here than matching training loss.
The two paths share the code that builds the projection tiles. Given
the same BF16 inputs and weights, I expected to be able to recover
every bit of the values we'd thrown away.

First I compared the reconstructed tiles to the pre-activations
written by forward. Then I fed both implementations the same incoming
gradient and compared `h`, the layer output, the gradient of `x` and
all three weight gradients. They matched bit for bit on the training
shape and on a small, uneven shape that exercises the edges of a
tile. This checks the switch from saving to recomputing. It doesn't
say that the first fused implementation and the original PyTorch
MLP have exactly the same rounding everywhere.

There was also a less obvious consumer of `g` and `u`. The training
code logged activation statistics using forward hooks on the three
linear layers. Calling our own kernel bypassed those modules, so we
could have made the benchmark faster simply by losing 24 statistics.

On a compiled step the logging path can run the projections for the
hooks. When the hooks don't use those values, the compiler drops
the extra products. I checked both sides of that claim. The logging
test still returned the same 302 statistics, and the profile on
ordinary steps showed no extra matrix multiplication calls. In eager
mode with hooks attached, the implementation still saves the two
projections for them.

## What did the MLP changes save together?

The individual experiments used different starting points. To
measure the whole improvement I ran the same trainer twice, with
the same loss and rotary kernels, and switched the MLP changes on
for the second run.

Over 200 timed steps after 20 warmups, training went from **451.40
to 388.69 ms per step**. That's 13.9% less time. A compiled validation
pass went from 2.40 to 1.83 seconds. Validation doesn't need gradients,
so it benefits from the forward epilogue without ever paying to
reconstruct the two projections.

What made recomputation worthwhile here was the size of the expansion.
We already had a narrow input, and could rebuild the wide matrices
one tile at a time. For a layer that shrinks its input, I'd redo that
calculation before reaching for the same trick.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · **Part 2** · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
