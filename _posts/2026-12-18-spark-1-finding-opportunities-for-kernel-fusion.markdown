---
title: "Optimizing Kernels for LLM Training on DGX Spark, Part 1/7: Finding Opportunities for Kernel Fusion"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
code_theme: slate
toc: true
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "How much time could we save by getting rid of one temporary tensor between rotary embeddings and normalization?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

{% include spark-contents.liquid %}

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

## How I read the profile

The Spark has an NVIDIA GB10 GPU. For this experiment I used PyTorch
2.14.1 with `torch.compile`. Each update processes a batch of 64 sequences
of 1,024 tokens through eight transformer layers. That's 65,536 tokens
in a single step. A millisecond saved in each layer is worth 75 seconds
over the training run, assuming the saving holds.

A *kernel* is a function the GPU runs in parallel over many pieces of
data. One way to profile a model is to time each Python call. That gets
awkward here. A call can return while the GPU is still working, and
the compiler can combine several Python operations into one kernel.
That last optimization is called *fusion*.

I let the model compile, recorded the GPU kernels during three steps,
and grouped them by the operations they performed. I could check that
each step ran the same sequence of kernels. There were 180 in forward,
355 in backward and 14 in the optimizer. The bars above add up to about
501 ms of GPU work. In the timing experiments below I'll measure how
long a training step takes from the outside, with the profiler out of
the way.

Why start with the third bar? The biggest bar contains matrix
multiplications that already use specialized GPU libraries. I had a
more concrete question about the third bar. Attention compares each
query to many keys. Rotating the query only touches pairs of numbers,
and normalization only needs a single head. How could preparing the
inputs cost as much as using them?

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

It helps to picture one head at one token. The query is the vector
this token will use to score earlier tokens. Each earlier token offers
a key. Their dot product determines how well they match. Rotating both
vectors by angles tied to their positions lets that dot product depend
on how far apart the tokens are. For the rotation alone, turning a query and key pair by the
same extra angle preserves their dot product. That's the intuition
behind rotary position embeddings, often called RoPE. Our model
then applies learned scales to individual coordinates. Those scales
can change the dot product, so the order of these operations matters.

So how do I tell whether the compiler has already fused these lines?

I opened the Python that `torch.compile` generated and searched for
the tensor shape `(64, 8, 1024, 64)`. Here's one query,
with the long kernel names shortened and launch arguments omitted.
In order, the dimensions are batch, head, position and coordinate.
The buffer numbers are temporary names the compiler chose for this
particular build.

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

There's a quick way to check this reasoning. Follow the lifetime of
`buf46` past the second call. If some other operation still reads it,
deleting the store would break that operation. Sure enough, at the end
of the generated forward function, `buf46` appears among the values
returned to PyTorch. The extra reader is the backward pass. We'll
have to give it a way to recover the row.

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
arrays. To get a bandwidth for `a + b`, I count two input reads and
one output write, then divide their combined size by elapsed time.
For `a.clone()` I count one read and one write. The arithmetic differs,
yet all three moved 225 to 230 GB/s. That gave me a useful rate for
estimating how long a pass over a large array might take.

A GiB contains 1,073,741,824 bytes, while a GB contains a billion.
So 3.5 GiB is about 3.76 GB. Divide by 228 GB/s and you get 16.5 ms.
In backward, two kernels exchange an equally large gradient in the
other direction. I counted the same seven layers for both passes.
Try halving the batch size below while keeping the sequence length fixed.

{% include spark-traffic.liquid %}

The 33 ms at batch size 64 prices just those two handoffs. It assumes
every read goes all the way to device memory. A read can hit the cache.
We've also left out the time backward spends reading the saved rotation
and the time a replacement would spend reading the original input.
Even half of 33 ms would be worth more than two minutes over the run.

How much memory can I **free** by removing those transfers? Reading and writing one 128 MiB buffer generates
256 MiB of traffic, but the buffer only occupies 128 MiB. A gradient
buffer might live for a single kernel call. A saved activation might
live from the start of forward to the end of backward. Their lifetimes
matter when we measure peak memory.

## Can PyTorch fuse this for us?

I put both operations in the same Python function and supplied the
derivative by hand to specify
which values backward would need. The compiler still chose to save a
full FP32 intermediate. It generated two forward kernels and three
backward kernels per layer, including a copy to change the layout of a
tensor. Summed GPU time went from 503.3 to 509.2 ms in those profiles.

I then tried selective activation checkpointing. This lets you ask
PyTorch to keep certain results and redo other operations during
backward. It got rid of the big saved intermediate. In a separate
wall-clock comparison the step went from 504.8 to 525.3 ms. The saved
tensor was gone, but we were still paying to move data between
kernels. And when I checked the gradients, something much more serious
was wrong.

I'll come back to that bug after deriving the backward pass.

Triton lets me write GPU kernels in Python. I wanted to control two
decisions. Which values should survive until the next *kernel*, and
which should survive until *backward*?

## How to keep a row local

Consider the first pair of coordinates, `x[0]` and `x[32]`. Rotating
them gives `c*x[0] - s*x[32]` and `s*x[0] + c*x[32]`, where `c` and
`s` are the cosine and sine of the angle. Swap the two halves of `x`
and negate the new first half, and you can do all 32 pairs at once.

{% include spark-rotation.liquid %}

Notice that rotation preserves the sum of squares. In exact arithmetic
we could compute the RMS before rotating. In floating point the order
can change the answer, so I kept the original order.

A Triton *program* is one instance of a kernel working on a block of
data. I can choose the block so that a single program sees a complete
row. If I split the 64 coordinates across independent programs, each
one could compute a partial sum of squares. None would know the scale
factor until they'd combined their partial sums.

Our tuned forward program handles 32 tokens and all eight heads for
both queries and keys. With 65,536 tokens, that gives us 2,048 programs
per layer. Program zero handles tokens 0 through 31. Program one takes
32 through 63. Within each group, all eight heads of the same token
use the same sines and cosines.

Here's how the program gets both halves of a pair. For simplicity,
`X` points at the beginning of one row. Adding a vector of offsets to
that pointer gives us a vector of addresses. The sign changes halfway
through the row.

```python
offsets = tl.arange(0, 64)
other = (offsets + 32) % 64
sign = tl.where(offsets < 32, -1., 1.)
x = tl.load(X + offsets).to(tl.float32)
partner = tl.load(X + other)
rotated_half = partner.to(tl.float32) * sign
```

For example, coordinate 3 reads its partner at 35 with a minus sign.
Coordinate 35 reads its partner at 3 with a plus sign. We can compute
both without constructing a second matrix containing the swapped rows.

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

The call to `tl.sum` is a *reduction*. It takes 64 values down to
one. Then `r * inv_rms` uses that single result at all 64 coordinates.
The real kernel handles many rows at once and reduces along the
coordinate axis of each row.

Look at the arguments to `tl.store`. We write the 64 normalized
values in BF16 and one reciprocal RMS in FP32. There's no store for
`r`. The program can keep that row in registers while it computes the
scale. Across all 524,288 rows of the query, those extra FP32 scalars
occupy just 2 MiB.

## What do we keep for backward?

PyTorch's generated forward pass kept `buf46` around for backward. Our
Triton operation tells PyTorch autograd which function to call when
the gradient arrives. We save the original BF16 queries and keys, the
sine and cosine tables, the learned weights and the reciprocal RMS
values. To recover `r`, we rotate the input again. That's a few
multiplications and additions per coordinate in exchange for keeping
the smaller BF16 input.

### Why the gradient needs a row average

Suppose I only care about the first coordinate after normalization.
Can changing the second one affect my answer? Start with a toy row
of two numbers, 3 and 4. Use unit weights and set epsilon to zero
for this example. The first output is 3 divided by the RMS of the
pair, about 0.849. Increase the second number to 6. The numerator
stays at 3, but the output drops to about 0.632.

{% include spark-rms.liquid %}

That dependence on every other coordinate is what makes the
derivative interesting. Let the row length be $$D$$, the reciprocal
RMS be $$a$$, and the normalized row be $$n$$.

$$
a = \left(\frac{1}{D}\sum_i r_i^2 + \epsilon\right)^{-1/2},
\qquad n_i = a r_i.
$$

The loss sees each normalized coordinate through its learned weight.
If the incoming gradient is `dy`, then the gradient with respect to
`n` is `v = dy * weight`. There are two paths from a coordinate
$$r_j$$ to the loss. One runs directly through $$n_j$$ and contributes
$$a v_j$$. The other runs through the scale factor shared by the
entire row. Differentiating the expression above gives

$$
\frac{\partial a}{\partial r_j} = -\frac{a^3 r_j}{D}.
$$

Every coordinate contributes $$v_i r_i$$ to the derivative of the loss
with respect to that scale factor. Multiplying their sum by the
derivative of $$a$$ and adding the direct path gives

$$
\frac{\partial L}{\partial r_j}
= a v_j - \frac{a^3 r_j}{D}\sum_i v_i r_i.
$$

Substitute $$n_i = a r_i$$ twice and the second term turns into
a product involving one row average. That form maps directly to
the same reduction we used in forward.

Here's the calculation for one row. The function `rotate_half`
performs the same signed swap as above.

```python
n = r * inv_rms
v = dy * weight
dr = inv_rms * (v - n * (v * n).mean())
dx = dr * cos - rotate_half(dr) * sin
```

The last line applies the transpose of the rotation matrix. For a
rotation this means turning by the opposite angle, hence the minus
sign. One program can normalize the gradient and rotate it back, so
`dr` never needs its own buffer.

### The gradient that goes the other way

There's one more gradient to compute. The same learned weight at
coordinate 3 gets used by **every** row. Its gradient is the sum of
`dy[3] * n[3]` down that entire column. For the input gradients we
summed across a row. For the weight gradients we sum down columns.
No single program sees all 524,288 rows.

Our backward programs each write a partial weight gradient. Separate
reductions add the partial results together. That final sum took about
0.2 ms per step in one profile. Trying to eliminate every last kernel
would have saved very little here.

The checkpointed PyTorch version got the weight gradient wrong here.
I narrowed the failure to a small example that computed both row and column sums,
then concatenated the two halves of the column sums. With 262,144
rows and 64 columns, all 64 column sums were wrong under compilation.
With 65,536 rows the example passed.

Looking at the generated code explained the discrepancy. A compiler
optimization that combined reductions along different axes wrote the
column sums to temporary tensors. The code returned a separate buffer
for the concatenated result without ever writing the sums into it.
Disabling that optimization on PyTorch 2.14.1 brought the relative
error in the small reproducer down to about one part in ten million.

The unmodified trainer used the same compiler optimization in other
places. It didn't concatenate those reductions, and I couldn't reproduce
the failure when I compared its compiled and eager gradients. But two compiled runs could have agreed
while sharing the same mistake. I added a comparison against eager
PyTorch, which runs the operations without that compiler pass.

## What did we actually save?

I first ran both the original operations and the fused kernel on the
same inputs, with the same incoming gradient. There's a trap in just
taking the difference between their outputs. Both use low precision.
If they disagree, which one is closer to the answer? I ran the math
again in FP64 and compared each implementation to that reference.

For example, on the full batch the largest absolute error in the
query input gradient fell from 0.0427 to 0.0329. For the key gradient
it fell from 0.0520 to 0.0349. The largest forward error was 0.0156
in both versions. Those tests let me check the local change. Whether
small differences accumulate over thousands of updates is a separate
experiment in Part 7.

Then I ran the trainer with the fused operation switched off and on,
keeping the same loss kernel. I discarded 20 steps to let compilation
and warmup finish, then timed 200 steps in each run.

| Measurement | Original | Fused |
|---|---:|---:|
| Training step | 493.79 ms | 457.32 ms |
| Peak allocation | 14.41 GiB | 13.44 GiB |
| Compiled validation | 2.63 s | 2.62 s |

The **36.5 ms per step** would add up to about 5m 42s over 9,375
updates. The validation result is useful too. During validation there's
no backward pass asking for the rotated rows. The compiler already
combined the forward operations well in that case.

The simple 33 ms calculation above is how I'd explain the opportunity
now. Before writing the kernel, I actually predicted **38 to 44 ms**,
based on a more detailed count of tensor reads and writes. That
estimate left out the sine and cosine tables and assumed the forward
kernel could get close to the 228 GB/s from the array benchmarks.
Dividing the bytes I counted by the measured duration gave about
179 GB/s in forward and 222 GB/s in backward. Those are effective
rates. I didn't have access to the hardware counters to measure actual
device memory traffic.

Why was the simpler forward pass so far off?

## Why did the compiled kernel use double precision?

My first suspicion was the rotation tables. Each sequence in these
batches starts at position zero. Position 17 always needs the same
angles. Yet the model was building one FP32 cosine table of shape
`(64, 1024, 64)` and a second table of sines. That's 16 MiB each.
A single shared copy of each table takes just 256 KiB.

I tried making the batch stride zero. Usually advancing the batch
index moves you to the next sequence's data. For these tables,
multiplying that index by zero sends every sequence to the same
address. The kernel still needs the position within the sequence.

The first result was discouraging. Across eight layers, backward
improved from 16.19 to 14.75 ms, but **forward got slower**, from
13.85 to 16.62 ms. Even a much smaller table hadn't fixed forward.

There was a numerical clue. Running the original Triton kernel
directly and running it under `torch.compile` on the same inputs gave
slightly different queries. The largest difference was 0.015625,
one BF16 spacing at that magnitude. I expected exactly the same
answer from the same kernel.

Look back at the addition in `rsqrt(mean_sq + eps)`. The sum of
squares was FP32. The small constant `eps` came from a Python float.
Triton's direct launcher passed it as FP32, while the compiled
wrapper passed it as FP64. The addition, reciprocal square root and
subsequent scaling all ran in double precision. One scalar had changed
the arithmetic for every element in the row.

{% include figure.liquid
    path="/assets/img/posts/spark/rotary-precision.webp"
    class="w-100"
    zoomable=true
    num=2
    alt="Casting epsilon alone cut forward time from 13.44 to 10.97 ms. With a shared table and fixed launch settings, forward took 9.63 ms and backward took 14.23 ms."
    caption="Each point sums eight rotary calls per pass, averaged over three profiled steps. The middle version changes only the precision of epsilon."
%}

I went back to the original kernel and changed just one thing. Casting
`eps` explicitly with `eps.to(tl.float32)` cut forward time from
13.44 to 10.97 ms in this new comparison. The final version combined that cast with a shared
table and fixed launch settings. It used 32 tokens per program for
forward and eight for backward, each with eight groups of 32 threads.

The revised compiled forward agreed bit for bit with its eager version.
The complete revision saved another 5.13 and 5.23 ms per training
step in two comparisons. The middle point in Figure 2 isolates
the cast in the kernel profile. The last point changes the table and
launch settings together, so it can't tell us how much each contributed.

The question I now ask when I open the generated code is who else
needs this buffer. The second forward kernel needed the rotated row
right away, so I could move its work into the first kernel. Backward
needed the same row much later. To get rid of the buffer altogether,
I had to work out how cheaply I could rebuild it.

In [Part 2](/blog/2026/spark-2-optimizing-the-mlp/), we'll try the same
trick on two 224 MiB tensors. This time, getting them back in backward
costs two matrix multiplications per layer.

---

**Part 1** · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
