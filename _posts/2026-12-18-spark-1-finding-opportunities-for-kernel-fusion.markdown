---
title: "Finding Opportunities for Kernel Fusion (Optimizing LLM Training on DGX Spark Part 1/7)"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
code_theme: slate
toc: true
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Why did rotating and normalizing queries and keys take as much GPU time as attention itself?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

{% include spark-contents.liquid %}

*From 84 to 47 minutes on the DGX Spark · Part 1 of 7*

In a profile of a 35-million-parameter transformer on the DGX Spark,
we found that **preparing the queries and keys for attention took
about as long as attention itself**. Rotary position embeddings and
normalization accounted for 64.4 ms per training step, compared with
63.2 ms for attention. Both measurements include the forward and
backward passes.

The comparison is surprising given the difference in computational
complexity. At a sequence length of 1,024, each query can participate
in as many as 1,024 dot products. To prepare that query, we rotate
32 pairs of coordinates and normalize a single vector of length 64.

What accounts for the similar execution times? The arithmetic tells us
very little about the cost of passing a tensor from one GPU kernel to
the next. In seven of our eight layers, the compiler generated a
128 MiB intermediate for the query alone. By changing where the model
computed and stored these intermediate values, we reduced training time
by **36.5 ms per step**.

This was one of several optimizations that reduced total training time
from 83m 59s to 47m 00s. Both runs used the same model and data for
9,375 updates and 100 validation passes, including the time to compile
the model and save the checkpoint. When we scored the final checkpoints
with a common evaluator, the optimized model's validation loss fell
between those of two runs of the original trainer. Part 7 examines how
much agreement to expect over the course of training.

## Measuring the cost of an operation

A *kernel* is a function that the GPU executes in parallel across many
elements of a computation. There are two distinct difficulties in
attributing GPU time to a line of PyTorch.

First, CUDA launches are asynchronous. A Python call can return while
the GPU is still executing its kernel. A CPU timer around the call
can therefore measure little more than the time required to submit
the work. Synchronizing after every call would force the CPU to wait
for the GPU and change the execution schedule we intended to measure.

{% include spark-timing.liquid %}

Second, the compiler can combine several operations into a single
kernel, an optimization known as *kernel fusion*. Even a perfect
measurement of the kernel's execution time would give us the combined
cost of those operations. There may be no separate duration to assign
to any one of them.

We used two measurements throughout these experiments.

* **GPU execution time** identifies where the model spends time. We
  recorded the start and end of each GPU kernel and grouped the
  kernels by the operations they performed. The generated code tells
  us which operations the compiler fused.
* **Wall-clock time per training step** measures the effect of a
  change on the trainer. We synchronized the GPU at the boundaries of
  the timed interval, subtracted time spent in validation and divided
  by the number of updates. This includes overhead outside the
  kernels and allows the CPU and GPU to overlap work within the
  interval.

We profiled the original trainer on the Spark's NVIDIA GB10 using
PyTorch 2.14.1, BF16 autocast and `torch.compile(mode="reduce-overhead")`.
Each step processes 64 sequences of 1,024 tokens. After ten initial
steps, we recorded three consecutive steps. Each executed the same
sequence of 180 forward kernels, 355 backward kernels and 14 optimizer
kernels. Together they accounted for 501.3 ms of GPU time per step.

{% include figure.liquid
    path="/assets/img/posts/spark/step-profile.webp"
    class="w-100"
    zoomable=true
    num=1
    alt="Standalone matrix multiplies took 195.9 ms, rotary and query/key normalization 64.4 ms, attention 63.2 ms and the SiLU gate 62.4 ms."
    caption="Mean GPU time per step over three profiled steps, grouped by operation. The blue bar includes rotation, normalization and scaling of both queries and keys."
%}

The largest category consists of matrix multiplications, most of which
already use specialized GPU libraries. The third bar suggests a more
specific optimization. Rotation and normalization operate on the same
64 coordinates. If a kernel already holds all 64 values to normalize
the row, what requires it to write them to memory first?

## Identifying a fusion opportunity

For each token, each attention head produces a query and a key.
The dot product of a query with a key contributes to the attention
score between their respective tokens. Our model transforms both
vectors before computing these scores.

```python
q, k = apply_rotary_pos_emb(q, k, cos, sin)
q = self.q_norm(q)
k = self.k_norm(k)
```

Rotary position embeddings (RoPE) rotate pairs of coordinates by
angles that depend on token position. A common rotation of two
vectors preserves their dot product. Consequently, the dot product
of the rotated vectors depends on the difference between the two
rotation angles. The subsequent RMSNorm operations divide each
vector by its root mean square, with a small constant for numerical
stability, and apply a learned scale to each coordinate. Those
coordinate-wise scales can change the dot product.

The three lines of Python specify the computation. To determine
which intermediate tensors the GPU actually writes, we inspected
the code generated by TorchInductor, the compiler backend used in
this experiment.

### Tracing the lifetime of a tensor

We searched for buffers of shape `(64, 8, 1024, 64)`. The dimensions
correspond to batch, head, position and coordinate. The following
excerpt retains the generated buffer names for a single query tensor.
We have abbreviated the kernel names and omitted launch arguments.

```text
rotate_and_reduce(..., buf46, buf49)
scale_and_cast(weight, buf46, buf49, buf52)
```

The first kernel rotates the query and computes the reciprocal RMS of
each row. It writes the rotated query to `buf46` and the reciprocal
RMS values to `buf49`. The second kernel reads both buffers, scales
the rows by their reciprocal RMS and the learned weights, and writes
the normalized query to `buf52` in BF16.

For every 64 values in `buf46`, there is **one** in `buf49`. By the
time the first kernel has computed that scalar, it has already read
every coordinate needed to produce the normalized row. If the row
remains in registers, the local storage available to GPU threads,
the same kernel can finish scaling it. A separate kernel cannot access
those registers and must read the row from a buffer in global memory.

{% include spark-handoff.liquid %}

There is a subtlety in this argument. Fusing the two kernels eliminates
the second kernel's *read*. Whether it also eliminates the first
kernel's *write* depends on who else consumes `buf46`.

At the end of the generated forward function, `buf46` appears among
the tensors returned to PyTorch. The backward pass uses the rotated
query to differentiate RMSNorm. Eliminating the buffer therefore
requires a change to both passes.

## Estimating the cost of the intermediate

The rotated query contains 64 × 8 × 1,024 × 64 values. Although
the normalized query is stored in BF16 at two bytes per value, the
rotated intermediate uses FP32 at four bytes per value. A single
copy occupies **128 MiB**.

Each of the query and key tensors incurs a write followed by a read.
The compiler already fused these forward operations in the first
layer, leaving seven layers with the two-kernel implementation. The
combined volume of the reads and writes in those layers is

```text
128 MiB × 2 × 2 × 7 = 3.5 GiB
```

To convert this byte count into a time estimate, we measured the
effective bandwidth of three simple operations on large arrays.
For `a.clone()` we counted one input read and one output write.
For `torch.add(a, b, out=out)` we counted two reads and one write.
For `torch.addcmul(c, a, b, out=out)`, which computes `a * b + c`
in one operation, we counted three reads and one write. Each array
occupied 2 GiB. Dividing the byte count for each operation by its
median duration over ten runs after warmup gave 225 to 230 GB/s.

At 228 GB/s, transferring 3.5 GiB (3.76 billion bytes) takes
approximately 16.5 ms. In the backward pass, the normalization
kernel writes the gradient of the rotated row and the rotation
kernel reads it. The gradient has the same size as the row. Counting
both exchanges across the same seven layers gives a retrospective
estimate of **33 ms per step**.

This estimate covers only those two exchanges. Some reads can hit
the cache, reducing traffic to device memory. We have also excluded
the cost of reading the saved rotation during backward and the cost
of reading the original input if we choose to reconstruct the
rotation. The calculation establishes the approximate scale of the
opportunity. Measuring the change in step time requires an experiment.

The distinction between **memory traffic** and **peak allocation**
will also matter. Writing and reading a 128 MiB buffer transfers
256 MiB through the interface between the kernels. The buffer itself
occupies 128 MiB. Its contribution to peak allocation depends on
which other tensors are live at the same time. A gradient may survive
for only two consecutive kernels, whereas an activation saved near
the beginning of forward can remain live until the end of backward.

## What did the compiler fuse?

We first implemented the two operations as a single PyTorch function
with a manually derived backward pass. The compiler retained a full
FP32 intermediate. It generated two forward kernels and three backward
kernels per layer, including a transpose copy. Summed GPU kernel time
increased from 503.3 to 509.2 ms per step in this comparison.

We then used selective activation checkpointing to control which
results PyTorch saved and which it recomputed during backpropagation.
This eliminated the large saved intermediate. In a separate timing
experiment, mean step time increased from 504.8 to 525.3 ms. The
compiled implementation also produced incorrect gradients for the
normalization weights. We isolate the source of that error below.

These experiments distinguish two decisions. Checkpointing determines
which values survive from forward to backward. Fusion determines
which values must cross a kernel boundary *within* a pass. We needed
control over both decisions.

## Implementing the fused forward pass

Triton lets us express a GPU kernel in Python by specifying what one
instance of the kernel, called a *program*, computes. For RMSNorm,
the natural unit of work is a complete row. Splitting the row across
independent programs would require combining their partial sums of
squares before any program could normalize its own coordinates.

Our tuned forward program processes all eight heads for 32 tokens,
for both the query and the key. That gives us 2,048 programs for
65,536 tokens. Program zero handles tokens 0 through 31, program
one handles tokens 32 through 63, and so on. All heads at a given
position share the same rotation angles.

### Computing the rotation

The first pair of coordinates in our implementation consists of
`x[0]` and `x[32]`. If `c` and `s` are the cosine and sine of
the rotation angle, the new coordinates are
`c*x[0] - s*x[32]` and `s*x[0] + c*x[32]`. The same calculation
applies independently to each of the 32 pairs.

Each rotation preserves the sum of squares. In exact arithmetic
we could therefore compute the RMS before rotating the row.
Floating-point rounding can break this equivalence, so we retained
the original order of operations.

To evaluate all pairs in parallel, we load each coordinate and its
partner. In this single-row example, `X` points to the start of the
row. Adding a vector of offsets to that pointer produces a vector
of addresses.

```python
offsets = tl.arange(0, 64)
other = (offsets + 32) % 64
sign = tl.where(offsets < 32, -1., 1.)
x = tl.load(X + offsets).to(tl.float32)
partner = tl.load(X + other)
rotated_half = partner.to(tl.float32) * sign
```

Coordinate 3 reads its partner at 35 with a negative sign. Coordinate
35 reads its partner at 3 with a positive sign. The signed permutation
of the row can be computed locally without writing a second matrix
of permuted values.

### Computing the normalization

The remaining operations share a single scalar. We compute the
mean square of the rotated row, add `eps` for numerical stability
and take the reciprocal square root with `rsqrt`.

```python
r = x * cos + rotated_half * sin
mean_sq = tl.sum(r * r, axis=0) / 64
inv_rms = tl.math.rsqrt(mean_sq + eps)
y = weight * (r * inv_rms)
tl.store(out + offsets, y.to(tl.bfloat16))
tl.store(saved_inv_rms, inv_rms)
```

The call to `tl.sum` is a *reduction*. It combines all 64 squared
coordinates into one sum. Multiplying `r` by `inv_rms` then applies
the same factor to all 64 coordinates. The full implementation performs
this reduction independently for each row in the program.

The two stores specify exactly what survives the kernel. We write
64 normalized values in BF16 and one reciprocal RMS in FP32. The
rotated row `r` remains local to the program. Across the 524,288
query rows, the reciprocal RMS values occupy only 2 MiB.

## Reconstructing the row in backward

The original backward pass read the rotated row directly from
`buf46`. We registered a custom backward function with PyTorch
autograd that instead saves the BF16 queries and keys, the sine and
cosine tables, the learned weights and the reciprocal RMS values.
Reconstructing each rotated coordinate from its original pair costs
two multiplications and an addition.

### Differentiating the shared scale

Although the rotation operates on pairs of coordinates, RMSNorm
couples every coordinate in the row. Consider the two-element row
`[3, 4]` with unit weights and zero epsilon. The first normalized
coordinate is approximately 0.849. Changing only the second input
from 4 to 6 reduces the first output to 0.632 because the denominator
increases.

{% include spark-rms.liquid %}

The slope in this example is one entry of the Jacobian of RMSNorm.
At the original input, increasing the second coordinate by a small
amount changes the first output at a rate of approximately −0.136.
We can account for all such dependencies with one reduction per row.

Let $$D$$ denote the row length, $$a$$ the reciprocal RMS of the
rotated row $$r$$, and $$n$$ the normalized row before applying the
learned weights.

$$
a = \left(\frac{1}{D}\sum_i r_i^2 + \epsilon\right)^{-1/2},
\qquad n_i = a r_i.
$$

Let `dy` be the gradient of the loss with respect to the output
of RMSNorm. The gradient with respect to `n` is then
`v = dy * weight`. There are two paths from $$r_j$$ to the loss.
The direct dependence of $$n_j$$ on $$r_j$$ contributes $$a v_j$$.
The second path runs through the scale factor shared by every
coordinate. Its derivative is

$$
\frac{\partial a}{\partial r_j} = -\frac{a^3 r_j}{D}.
$$

Every coordinate contributes $$v_i r_i$$ to the derivative of the
loss with respect to the scale factor. Multiplying their sum by the
derivative of $$a$$ and adding the direct contribution gives

$$
\frac{\partial L}{\partial r_j}
= a v_j - \frac{a^3 r_j}{D}\sum_i v_i r_i.
$$

Substituting $$n_i = a r_i$$ and $$n_j = a r_j$$ expresses the entire
cross-coordinate dependence as the row average of `v * n`. The
derivative can now be evaluated using the same pattern of a reduction
followed by elementwise operations that we used in forward.

```python
n = r * inv_rms
v = dy * weight
dr = inv_rms * (v - n * (v * n).mean())
dx = dr * cos - rotate_half(dr) * sin
```

The last line applies the transpose of the rotation matrix. For a
rotation, this is equivalent to reversing the angle, which accounts
for the minus sign. A single program can compute the derivative of
RMSNorm and apply the inverse rotation, eliminating the intermediate
gradient buffer `dr`.

### Reducing the weight gradients

The gradient of a learned scale has a different dependency structure.
For example, coordinate 3 uses the same weight in all 524,288 rows.
Its gradient is the sum of `dy[3] * n[3]` over those rows. Computing
input gradients requires a reduction **across each row**, while
computing weight gradients requires a reduction **down each column**.

Each backward program sees only a subset of the rows. We therefore
write a partial weight gradient per program and combine the partial
gradients in separate reductions. Those final reductions took about
0.2 ms per step in one profile.

### A failure specific to the compiled backward pass

The checkpointed PyTorch implementation produced incorrect weight
gradients. We reduced the failure to a computation that split a
matrix into two halves, computed both row and column sums, and
concatenated the two sets of column sums. With 262,144 rows and 64
columns, all 64 column sums were wrong under compilation. With
65,536 rows, the same computation passed.

TorchInductor had combined reductions along different axes. The
generated kernels wrote the column sums into temporary tensors, but
the compiled function returned a separate buffer for the concatenation
without copying the results into it. Disabling the mixed-order
reduction optimization on PyTorch 2.14.1 reduced the relative error
in the reproducer from approximately 1 to about one part in ten million.

The original trainer used mixed-order reductions elsewhere, without
this concatenation. We did not observe the failure when we compared
its compiled gradients against eager PyTorch. This comparison is
particularly important when evaluating compiler optimizations. Two
compiled implementations could agree because they share the same
incorrect transformation.

## Evaluating the fused implementation

### Numerical accuracy

We evaluated the original operations and the fused kernel on the same
inputs with the same incoming gradient. Since both implementations use
low precision, the difference between them does not identify which
one introduced more error. We evaluated each against a common FP64
reference.

On the training shape, the maximum absolute error in the gradient
of the query input fell from 0.0427 to 0.0329. For the key input
gradient, the error fell from 0.0520 to 0.0349. The maximum forward
error was 0.0156 in both implementations. These measurements test
the operation at fixed inputs. They leave open how small numerical
differences accumulate over thousands of optimizer updates.

### Training and validation time

To isolate the change to rotation and normalization, we ran two
configurations of the trainer with the same loss kernel. Both used
an optimized cross-entropy implementation that was absent from the
initial profile. We discarded 20 warmup steps and timed the next
200 steps in each configuration.

| Measurement | Original | Fused |
|---|---:|---:|
| Training step | 493.79 ms | 457.32 ms |
| Peak allocation | 14.41 GiB | 13.44 GiB |
| Compiled validation | 2.63 s | 2.62 s |

Fusion reduced mean step time by **36.47 ms**. If the saving persisted
for all 9,375 updates, it would account for about 5 minutes and 42
seconds of the full training run. Peak allocation fell by 0.97 GiB,
even though the two pairs of transfers we identified accounted for
7 GiB of traffic per step.

The difference in validation time was much smaller. During validation,
there is no backward pass that needs the rotated rows. The compiler
could already fuse the forward operations effectively in this setting.

### Comparing the estimate with the result

The 33 ms calculation above is a retrospective estimate of the cost
of two specific transfers. Our original forecast, based on a more
detailed inventory of tensor reads and writes, was **38 to 44 ms**.
It omitted the sine and cosine tables and assumed the fused kernel
would approach the 228 GB/s we measured on large arrays.

Including the tables, we estimated that each forward call transferred
about 306 MB in 1.71 ms and each backward call about 440 MB in 1.99 ms.
The corresponding effective rates were about 179 and 222 GB/s.
We did not have access to the hardware counters required to measure
actual device memory traffic. The difference in effective rates did,
however, suggest a further experiment. Could reducing the size of the
rotation tables improve forward performance?

## How a scalar changed the precision of the forward pass

Every sequence in these batches starts at position zero. The rotation
angles at position 17, for example, are identical across all 64
sequences. The original implementation constructed separate FP32
sine and cosine tables of shape `(64, 1024, 64)`, each occupying
16 MiB. A single shared copy of each table occupies 256 KiB.

We set the batch stride of the tables to zero. Advancing the batch
index then leaves the address unchanged, while advancing the position
index still selects the next set of angles.

In the first comparison, the eight backward calls improved from
16.19 to 14.75 ms in total. The forward calls, however, slowed from
13.85 to 16.62 ms. In two whole-step comparisons the smaller table
increased training time by 2.44 and 1.33 ms.

An independent numerical observation helped explain the unexpectedly
low effective bandwidth of the forward kernel. Running the original
Triton kernel directly and running it under `torch.compile` on
identical inputs produced slightly different queries. The largest
difference was 0.015625, the distance between adjacent BF16 values
at that magnitude.

The discrepancy arose in `rsqrt(mean_sq + eps)`. The mean square
was FP32. Triton's direct launcher also passed the Python constant
`eps` as FP32, whereas the compiled wrapper passed it as FP64.
That single scalar promoted the addition, the reciprocal square root
and the subsequent scaling of every element to double precision.

{% include figure.liquid
    path="/assets/img/posts/spark/rotary-precision.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Casting epsilon alone cut forward time from 13.44 to 10.97 ms. With a shared table and fixed launch settings, forward took 9.63 ms and backward took 14.23 ms."
    caption="Each point sums eight rotary calls per pass, averaged over three profiled steps. The middle version changes only the precision of epsilon."
%}

To isolate the effect of precision, we restored the original tables
and changed only the type of `eps`. An explicit `eps.to(tl.float32)`
cast reduced forward time from 13.44 to 10.97 ms in this comparison.
The final version also shared the rotation tables and fixed the
launch configuration at 32 tokens per program for forward and eight
for backward, each with eight groups of 32 threads. Figure 2 groups
these last changes together, so their individual contributions cannot
be inferred from that comparison. Why the smaller tables initially
slowed the forward pass remains unresolved.

The revised compiled forward pass agreed bit for bit with the same
kernel in eager execution. Together, the changes reduced training time
by a further 5.13 and 5.23 ms per step in two comparisons.

## Which intermediates can we eliminate?

The lifetime of the rotated query determined the design of the kernel.
The next forward operation needed the row immediately, so it could
consume the row in registers. Backward needed it much later, so we
had to retain enough information to reconstruct it. The low arithmetic
cost of a rotation made that tradeoff favorable.

In [Part 2](/blog/2026/spark-2-optimizing-the-mlp/), each intermediate
occupies 224 MiB, and reconstructing a single coordinate requires a
dot product with 512 terms. The same analysis leads to a quantitative
question. How much additional computation can we afford in backward
before it outweighs the cost of saving the tensors in forward?

---

**Part 1** · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
