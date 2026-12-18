---
title: "Optimizing the MLP (Optimizing LLM Training on DGX Spark Part 2/7)"
date: 2026-12-18 12:06:00 +0800
published: false
layout: distill
code_theme: slate
toc: true
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Recomputing two projections in each MLP added 16 matrix products to backpropagation and saved 13 ms per training step on the DGX Spark."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

{% include spark-contents.liquid %}

*From 84 to 47 minutes on the DGX Spark · Part 2 of 7*

In each of our eight transformer layers, we stopped saving the two
projections that feed the gate in the multilayer perceptron (MLP).
We recomputed them during backpropagation and tuned the backward
kernel for this additional work. On the DGX Spark, the revised model
performed **16 more matrix multiplications** per step, finished each
step **about 13 ms faster** and used **3.5 GiB less peak memory**.

The cost of this *activation recomputation* depends on what we
discard. In Part 1 we could recover one coordinate of a rotated vector
with two multiplications and an addition. Recovering one coordinate
of either MLP projection takes a dot product with 512 terms. How
could repeating that much work save time?

The two projections together occupy seven times as much memory as
their input. We hypothesized that we could reconstruct them from
that input faster than we could write them to memory and read them
back. To do this, we would need to compute a few rows and columns
at a time and use the results immediately to compute gradients.
Across eight layers, this would eliminate 3.5 GiB of reads in the
backward pass and the same volume of writes in the forward pass.

In the compiled model, the eight kernels that computed the gate
gradients took **0.44 ms longer** in total. The corresponding forward
kernels took **14 ms less**.

## The two inputs to the gate

Our MLP applies the following operations to the input `x`.

```python
g = self.gate_proj(x)
u = self.up_proj(x)
h = F.silu(g) * u
out = self.down_proj(h)
```

Each row of `x` contains 512 features for one token. The gate and up
projections apply different learned weights to that row. Each produces
1,792 features. The third line scales each feature of the up projection
`u` by a function of the corresponding feature of the gate projection
`g`. The down projection then combines the 1,792 features of `h` into
512 output features.

For a single feature, the third line computes

$$
h = \underbrace{g\,\sigma(g)}_{\text{SiLU}(g)}\, u,
\qquad \sigma(g) = \frac{1}{1+e^{-g}}.
$$

Fix the up projection at 6 and vary the gate projection. When `g` is
zero, the output is zero. When `g` is 2, the multiplier is about 1.76
and the output is about 10.57. Only the sigmoid is bounded between
zero and one. Multiplying it by `g` allows the gate to amplify a
feature or, for negative `g`, reverse its sign.

Our batch contains 64 sequences of 1,024 tokens each. In BF16, each
of `g` and `u` occupies 65,536 × 1,792 × 2 bytes, or **224 MiB**.
The compiler already fuses SiLU and the elementwise multiplication
into one GPU kernel. That kernel reads all 448 MiB of results that
the two matrix multiplications just wrote.

## Combining the projections

Since both projections use the same input, we can compute them with
one matrix multiplication. We stack the rows of the gate weights above
the rows of the up weights. In the result, the first 1,792 columns
contain `g` and the remaining 1,792 contain `u`. We can take two views
of this 3,584-column matrix without copying any data.

The combined product saves a kernel launch and may allow the GPU to
reuse more of the input. To test whether it ran faster, we timed both
layouts with the batch size, data type and matrix orientations used by
the model. We also timed the corresponding products for the gradients
of the input and weights.

| Product for one layer | Separate | Stacked |
|---|---:|---:|
| Forward | 4.001 ms | 4.198 ms |
| Input gradient | 2.996 ms | 2.851 ms |
| Weight gradients | 2.836 ms | 3.190 ms |
| Sum of products | 9.833 ms | 10.238 ms |

For each product, we report the median GPU time over seven trials of
20 calls each. The separate column sums the times for the gate and up
products. We computed the totals before rounding. These measurements
exclude the cost of constructing the stacked weight matrix and adding
the two input gradients. We also excluded the down projection, which
is identical in both cases.

Stacking reduced the time to compute the input gradient from 2.996 to
2.851 ms. It increased the time for both the forward product and the
weight gradients. Since we can choose the layout independently for
each calculation, we can still use a single product for the input
gradient.

Both forward layouts write 448 MiB and leave the gate to read all
448 MiB back. Eliminating that read requires the kernel that computes
the projections to apply the gate itself.

## Fusing the gate with both matrix products

Consider the first 128 tokens and the first 64 features of `h`. This
128 × 64 rectangle, or *tile*, depends on exactly the same rectangle
in each of `g` and `u`. We assign both rectangles to one instance of
a Triton kernel, called a *program*. As soon as the program finishes
the two products for its tile, it has everything it needs to compute
the corresponding entries of `h`.

The fused kernel keeps the stacked weight layout but computes two
matching tiles in place of one wide output matrix.
For example, feature 17 uses row 17 of the stacked matrix for the
gate and row 1,809 for the up projection. At the start of each layer
we concatenate the two weight matrices along their rows and convert
the result to BF16. Building this buffer requires a copy, which
took 0.051 ms per layer in isolation.

### When can we apply the gate?

Suppose a token has four input features `[1, 2, 3, 4]` and
the program processes two features per iteration. Each projection
has its own row of four weights. The last column shows how
each half of the input contributes to the two dot products.

{% include spark-products.liquid %}

The first two terms give 5 for the gate and −2 for the up projection.
Applying the gate to these partial sums would give a negative output.
The remaining two terms contribute −3 and 7, respectively. The final
sums are 2 and 5, so the output is positive. Since SiLU is nonlinear,
we must accumulate the entire gate dot product before applying it.
Once both sums are complete, the program can combine them without
first writing them to memory.

### Computing 8,192 outputs per program

In the full kernel, each iteration reads a 128 × 32 slice of the
input. Multiplying it by a 32 × 64 slice of the transposed gate
weights adds 32 terms to each of the 8,192 running sums in the gate
tile. We reuse the same input slice with a second 32 × 64 slice of
weights to update the up tile.

This PyTorch example shows the indexing for the first tile. The
weight matrices `Wg` and `Wu` follow the `nn.Linear` convention, with
one row per output feature and one column per input feature. The
transpose puts the 32 selected input features along the dimension
we sum over.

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

Running the Python loop as written would launch many small GPU
operations. In Triton, the entire loop runs inside one program.
Each iteration loads `a` once and uses it in two `tl.dot` calls with
BF16 inputs and FP32 running sums. After 16 iterations, both sums
include all 512 terms. The program then applies the gate in the
*epilogue*, the part of the kernel that processes the completed
sums before writing the output.

We divide the batch into 512 groups of 128 tokens and the output
into 28 groups of 64 features. Each of the resulting 14,336 programs
can finish its tile independently. Splitting a 512-term dot product
between two programs would require a separate reduction to combine
their partial sums before applying the gate.

### Preserving the BF16 rounding

The conversions on the last few lines of the example reproduce a
rounding step in the original code. Writing `g` and `u` to memory
rounded the FP32 sums to BF16. The gate then converted them back to
FP32 for the elementwise operations.

For example, the FP32 value 1.003 rounds to 1.0 in BF16. Converting
it back to FP32 gives 1.0, so SiLU receives 1.0. Applying SiLU
directly to the accumulator would give it 1.003. We keep the
conversions even when the values stay in registers. To reconstruct
the same projections in the backward pass, we have to reproduce
this rounding step as well.

### The down projection spans 28 tiles

Each of the 512 outputs of the down projection depends on **all
1,792** features of `h` for one token. A program has only 64 of
them. Computing even one output would require combining contributions
from 28 feature tiles. We therefore write `h` to memory and compute
the down projection in a separate matrix multiplication. We also
keep `h` for the backward pass.

## Which activations determine the gradients?

In our first fused implementation we still wrote `g` and `u` to
memory. Applying the gate in the epilogue eliminated the forward
read. To see why we saved both projections for the backward pass,
consider the gradients of each operation in reverse order.

Let `Wd` be the down projection's weight matrix and `dout` the
gradient of the loss with respect to `out`. We use the same `d`
prefix for the other gradients. Each feature of `h` contributes
to 512 output features. To compute its gradient, we multiply the
512 incoming gradients for that token by the weights connecting
the feature to those outputs and sum over outputs. In matrix form,
`dh = dout @ Wd`.

A weight, in turn, contributes to the output of every token. Its
gradient sums over tokens. For one output feature and one input
feature, we take the dot product of the corresponding columns of
`dout` and `h`, each with 65,536 entries. This gives one entry of
`dWd = dout.T @ h`. Computing this gradient is why we save `h`.

The gate acts independently on each feature. Write the sigmoid of
`g` as $$s$$. Its derivative is $$s(1-s)$$. Applying the product rule
to SiLU gives

$$
\frac{d}{dg}(g s) = s + g s(1-s)
                 = s\left[1 + g(1-s)\right].
$$

Multiplying this derivative by `u` and the incoming gradient `dh`
gives `dg`. For `du`, the multiplier on `dh` is SiLU itself.

```python
# out = h @ Wd.T
dWd = dout.T @ h
dh = dout @ Wd

s = g.sigmoid()
dg = dh * u * s * (1 + g * (1 - s))
du = dh * g * s
```

Consider the earlier example with `g = 0` and `u = 6`. For an incoming
`dh` of 1, the sigmoid is 0.5 and `du` is zero. The derivative of SiLU
at zero is 0.5, so `dg` is **3**. Now change only the up projection
from 6 to 600. The forward result is still `h = 0`, but `dg` becomes
**300**. Even with the incoming gradient fixed, the saved value of
`h` cannot distinguish the two cases. We need access to the values
before the gate.

## Fusing the gate derivative

The matrix product that computes `dh` produces another 224 MiB
tensor. Each tile of `dh`, together with the matching tiles of `g`
and `u`, determines the corresponding tiles of `dg` and `du`. We
compute both gradients in the epilogue of `dout @ Wd`. This eliminates
a write and a read of `dh`. As in the forward pass, we round `dh` to
BF16 where the original product would have written its result. We
evaluate the derivatives in FP32 and write `dg` and `du` in BF16.

The next matrix product determines how we lay out these gradients.
Since both projections read `x`, each contributes to its gradient.
Computing the contributions separately gives

```python
dx = dg @ Wg + du @ Wu
```

If we place the gradients side by side and stack the weights
vertically, the two terms become the first and second halves of a
single dot product.

```python
dpre = torch.cat([dg, du], dim=1)
W1 = torch.cat([Wg, Wu], dim=0)
dx = dpre @ W1
```

The first line illustrates the layout of `dpre`. In the kernel
we avoid the concatenation by writing `dg` and `du` directly into
the two halves of `dpre`. We already built `W1` for the forward pass.
The combined product also eliminates a separate pass to add two
64 MiB input gradients.

The two expressions agree in exact arithmetic. With BF16 outputs,
the separate products round each contribution before the addition.
The combined product rounds the final sum. To check the effect on
the MLP, we compared both implementations with an FP64 reference.
In one test the largest absolute error in the input gradient was
0.00523 for the original MLP and 0.00512 for the fused version.
This comparison covers the entire MLP, so it cannot isolate the
effect of changing the order of summation.

Our first implementation also combined the weight gradients into
`dpre.T @ x`. With both epilogues and both combined gradient products,
the time per training step fell from **458.45 to 417.38 ms**. This
41.1 ms reduction came with no change in peak allocation, which
remained at 13.44 GiB. We still saved both projections.

The isolated timings suggested that the weight gradients would be
faster as separate products. We could compute `dg.T @ x` and `du.T @ x`
using views into the two halves of `dpre`. We made that change and
measured a saving of about 1.5 ms per step in one comparison. The
difference was small relative to the variation between runs.

## A redundant gradient conversion

Both `dout @ Wd` and `dout.T @ h` use a BF16 copy of `dout`. When
we inspected the compiled backward pass, we found that the preceding
normalization kernel already produced this copy. A separate kernel
converted the same FP32 gradient to BF16 again.

At 65,536 rows by 512 columns, each redundant conversion reads
128 MiB and writes 64 MiB. Across eight layers the extra traffic
amounts to 1.5 GiB per step, or about 7 ms at 228 GB/s.

The two products can use different views of the same data. The
weight gradient requires a matrix with the batch and sequence
dimensions flattened into one row index. The kernel computing `dh`
can accept the original shape. Flattening a contiguous tensor here
requires no copy, but the placement of the reshape might affect
whether the compiler shares the conversion.

We tested two changes independently and together. We passed the
unflattened gradient to the backward kernel and changed the order
of the products to compute the weight gradient first. If the compiler
shared the conversion, we expected the number of standalone cast
calls to fall by eight per step.

| Change | Calls | Cast time |
|---|---:|---:|
| Original | 15 | 12.24 ms |
| Skip reshape | 7 | 5.74 ms |
| Weight gradient first | 7 | 5.73 ms |
| Both | 7 | 5.63 ms |

Either change eliminated all eight redundant calls with this
compiler. The seven remaining calls came from the attention output
projection. We checked whether the normalization kernel took longer
once both products used its BF16 output. Its total time stayed near
21.6 ms per step. With both changes in place, two comparisons of
complete training steps showed savings of 6.59 and 6.63 ms.

## The cost of recomputing the projections

The only operation in the backward pass that uses `g` and `u` is the
gate derivative. The program computing one tile of `dh` could rebuild
just the two tiles it needs, use them to compute `dg` and `du`, then
discard them.

The backward pass already has the BF16 input `x` for the weight
gradients and the two BF16 weight matrices for the input gradient.
The input occupies 64 MiB and the weights together occupy 3.5 MiB.
From those tensors we can reconstruct 448 MiB of projections per
layer. Across eight layers we would eliminate 3.5 GiB of writes in
the forward pass and 3.5 GiB of reads in the backward pass.

{% include spark-gate-traffic.liquid %}

The 7 GiB counts only transfers of `g` and `u`. The change in total
device memory traffic also depends on how often programs reload the
inputs and weights and how many of those reads hit the cache.

Reconstructing the projections requires two extra matrix products
per layer. Counting two operations per multiply-add, the 16 products
require 16 × 2 × 65,536 × 512 × 1,792 ≈ **1.92 trillion operations**.
We measured 60 trillion operations per second for an isolated BF16
product of this shape. At that rate, the time to repeat the products
is close to the time to transfer the saved projections at 228 GB/s.

```text
Math    1.92 TFLOP ÷ 60 TFLOP/s ≈ 32 ms
Memory  7 GiB ÷ 228 GB/s        ≈ 33 ms
```

Subtracting these estimates would assume that the GPU spends
separate intervals computing and transferring data. In both versions
of the backward kernel the GPU can overlap the two. Both versions
also compute `dh` and write the gradient tiles. Replacing reads with
arithmetic changes how much of that work can overlap.

We can instead estimate how much longer the backward pass could
take before recomputation stops saving time. Validation already
runs the forward kernel without saving the projections. We measured
about 2.84 ms per full batch per layer in validation, compared with
4.59 ms in training. If eliminating the stores saved the same
1.75 ms per layer in training, a slowdown of less than 1.75 ms per
layer in the backward pass would still leave a net saving.

## Scheduling three matrix products in one kernel

The backward kernel now computes three products for the same tile,
the two projections and `dout @ Wd`. We first kept the original
64 × 128 output tile, with 64 terms per iteration for `dout @ Wd`
and three pipeline stages. In one sweep, recomputing the projections
took 5.61 ms per call, compared with 5.06 ms for the kernel that
read them from memory. This slowdown of 0.55 ms was smaller than
the 1.75 ms we expected to save in the forward pass. We then tested
whether the best settings for a single matrix product still held
for three.

{% include figure.liquid
    path="/assets/img/posts/spark/mlp-tiles.webp"
    class="w-100"
    zoomable=true
    num=1
    alt="With 32 terms and four stages, the 64 by 128 tile took 6.17 ms and the 128 by 64 tile took 4.81 ms. Reading saved activations took 5.06 ms."
    caption="Changing the loop settings had opposite effects on the two tile shapes. Each point measures one backward call in isolation. The dashed line marks the time for the kernel that reads saved projections."
%}

In each of the four configurations, a program uses four *warps*,
groups of 32 GPU threads. Both tile shapes cover 8,192 outputs.
The wider tile reuses each input row across more features. The
taller tile reuses each weight across more tokens.

A single tile of 8,192 FP32 running sums takes 32 KiB across the
program. The program must also retain the reconstructed gate and up
values while it accumulates `dh`. The compiler can reuse storage as
soon as a value is no longer needed.

The horizontal axis varies two loop settings together. The first
determines how many terms of `dout @ Wd` we accumulate per iteration.
A 512-term dot product takes eight iterations of 64 terms or sixteen
iterations of 32 terms. For `g` and `u` we always use the same
32-term loop as in the forward pass.

The second setting determines the number of pipeline stages. For
example, while the GPU multiplies the slices for iteration 3 it can
already fetch the inputs for iteration 4. More stages can increase
the overlap between loads and arithmetic at the cost of keeping more
data in storage at once.

Switching from a 64 × 128 tile to a 128 × 64 tile
doubles the number of tokens that share each weight and halves
the number of features that share each input row. This changes which
data the program can reuse across the tile.

With the 64 × 128 tile, changing from 64 terms and three stages to
32 terms and four stages increased the time per call from 5.61 to
6.17 ms. With the 128 × 64 tile, the same change reduced it from
5.39 to **4.81 ms**. Had we chosen the loop settings on the original
tile and then varied the shape, we would have discarded the fastest
configuration.

To isolate the effect of pipeline depth, we fixed the tile at
128 × 64, the loop at 32 terms and the number of warps at four.
Three stages took 5.02 ms, four took 4.83 ms and five took 6.00 ms.
A repeat with four stages took 4.72 ms. We chose four stages. The
timings alone cannot explain the slowdown at five stages. That
would require measurements of register and shared memory use for
each configuration.

## Measuring recomputation in the compiled model

{% include figure.liquid
    path="/assets/img/posts/spark/mlp-recompute.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Recomputing reduced forward time from 36.61 to 22.54 ms. Backward went from 37.31 to 37.75 ms."
    caption="Recomputation saved 14.07 ms in the forward kernels while adding 0.44 ms to the backward kernels. Times sum over eight layers and average over three profiled steps. Both versions share the BF16 gradient."
%}

The tuned backward kernel was faster in isolation and slightly slower
in the compiled model. Averaged over three profiled steps, the eight
backward calls took 37.75 ms with recomputation and 37.31 ms with
saved projections. The extra **0.44 ms** amounts to about 0.055 ms
per layer. In the forward pass, eliminating the stores saved
**14.07 ms**, or about 1.76 ms per layer.

The 0.44 ms difference includes the cost of the additional products,
the saving from eliminating the reads and the effect of changing the
tile and pipeline settings. Three profiled steps give us little
precision on a difference this small. We can, however, estimate the
throughput of the entire kernel. The three products per layer account
for about 2.89 trillion operations across eight layers. Dividing by
37.75 ms gives about 76 trillion operations per second. Our earlier
estimate used 60 trillion operations per second, measured with a
different implementation of a standalone product.

Figure 2 covers only the kernels that evaluate the gate and its
derivative. In the same profile, the full backward pass fell from
264.20 to 262.17 ms. Changes in the time spent in other kernels can
exceed the difference between the two gate kernels.

To measure the effect on training, we alternated runs with saved
and recomputed projections. We discarded 20 warmup steps and timed
200 steps per run.

| Training measurement | Save | Recompute |
|---|---:|---:|
| First pair | 401.81 ms | 388.85 ms |
| Second pair | 402.31 ms | 389.30 ms |
| Peak allocation | 13.41 GiB | 9.91 GiB |

The two pairs gave savings of 12.96 and 13.01 ms per training step.
Peak allocation fell by almost exactly 3.5 GiB, the combined size of
the projections we previously kept until the backward pass.

## Checking the reconstructed values

Both passes use the same code to compute the projection tiles. With
the same BF16 inputs and weights, the same accumulation order and
the same rounding step, we expected the reconstructed values to
match the saved values bit for bit.

We first compared the reconstructed tiles directly with `g` and `u`
as written by the forward kernel. We then gave the two implementations
the same incoming gradient and compared `h`, the layer output, the
gradient of `x` and all three weight gradients. Every comparison
matched bit for bit on the training shape and on a small, uneven
shape that exercises partially filled tiles. This check isolates the
switch from saving to recomputing. The earlier change to a single
product for the input gradient can still introduce rounding differences
relative to the original PyTorch MLP.

### Preserving activation statistics

The training code also uses the projections to log activation
statistics. It registers forward hooks on the three linear layers.
Calling our kernel directly bypasses those modules, which would
remove three statistics per layer, or 24 across the model.

In compiled training, we call the projection modules so their hooks
can use the outputs. On steps when the hooks ignore those outputs,
the compiler can eliminate the extra products. We checked the two
cases separately. The logging test returned all 302 statistics, and
the profile of ordinary steps showed no extra matrix multiplication
calls. In eager mode with hooks attached, we still save the two
projections for the hooks.

## The combined effect on training

The individual experiments used different baselines. To measure the
combined effect, we ran the same trainer twice with the same loss and
rotary kernels. We enabled all the MLP changes in the second run.

Over 200 timed steps after 20 warmups, training time fell from
**451.40 to 388.69 ms per step**, a reduction of 13.9%. A compiled
validation pass fell from 2.40 to 1.83 seconds. Validation benefits
from the fused forward kernel and has no backward pass in which to
recompute the projections.

The MLP expanded a 64 MiB input into two projections totaling
448 MiB. We already needed that input for the weight gradients, and
each program could reconstruct exactly the entries it needed for
the gate derivative. For a layer that reduces the feature dimension,
there are fewer bytes to save per input row. For such a layer we
would measure both passes again. Recomputing the projections saves
time only if the extra work in the backward pass costs less than
we save by omitting the forward stores.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · **Part 2** · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
