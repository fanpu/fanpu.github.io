---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 2: Kernel Fusion"
published: false
short_title: "Kernel Fusion"
series: spark-kernels
part: 2
layout: distill
tags: [machine-learning]
cover: lake_tekapo_snow_mist.webp
cover_preview: lake_tekapo_snow_mist_preview.webp
caption: Lake Tekapo, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "Fusing the rotary embedding with the query and key RMSNorm into one kernel, what torch.compile had already fused on its own, and why a faster RMSNorm from a library made training slower."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

Kernel fusion means doing several operations inside one GPU kernel, so the
results passed between them stay on the chip instead of being written to
memory and read back. My first hand-written kernel for this model fused three
lines of the attention block, the rotary embedding and the RMSNorm of the
queries and of the keys. In the forward pass it moves about a third of the
bytes the compiled code moved, and it made each training step 36.5 ms faster,
which cut the projected run time by 7.0%.

{% include spark-kernels-series.liquid %}

Part 1 showed that the elementwise kernels here already run at copy speed, so
a faster version has to move fewer bytes, and fusion is the most direct way to
do that. This post works through one fusion, including what `torch.compile`
had already fused by itself, and then a library kernel that was up to twice as
fast on its own but made the training step 25.7% slower.

## The three lines

In each attention layer, right after the query and key projections, the model
runs these three lines.

```python
query_states, key_states = apply_rotary_pos_emb(
    query_states, key_states, cos, sin
)
query_states = self.q_norm(query_states)
key_states = self.k_norm(key_states)
```

The rotary embedding rotates pairs of numbers in each 64-number head vector by
an angle that depends on the token's position, which is how attention knows
where each token sits. Then `q_norm` and `k_norm` are RMSNorms. Each divides a
head vector by the root mean square of its entries and multiplies by a learned
64-number weight. Normalizing queries and keys this way is often called
QK-norm, and it helps keep attention scores from growing too large.

None of these lines does much arithmetic, so all of them are memory-bound and
their cost is the bytes they move. One query tensor holds 64 sequences, 8
heads, 1,024 positions and 64 numbers per head, and in bf16 that is

$$
\begin{aligned}
&64 \times 8 \times 1024 \times 64 \times 2 \text{ bytes} \\
&= 67{,}108{,}864 \text{ bytes} = 64 \text{ MiB}.
\end{aligned}
$$

The key tensor is the same size.

A rotated query stored between the rotation and the norm takes twice that,
128 MiB, because it is in float32, at 4 bytes per number instead of 2. Autocast
doesn't run everything in bf16. It runs matrix multiplies in bf16, so the query
comes out of its projection that way, but it leaves multiplies and adds of
individual numbers in whatever types their inputs have. The cos and sin tables
are float32, and when PyTorch multiplies a bf16 number by a float32 one, the
result is float32. So the rotation turns a bf16 query into a float32 one. The
norm then computes in float32 as well, because the model's RMSNorm casts its
input to float32 before squaring it. The result only goes back to bf16 when
attention, another operation autocast runs in bf16, takes it as input.

## What the compiler already fused

If every operation ran as its own kernel, each intermediate would make a round
trip through memory. `torch.compile` avoids most of that by itself, because its code
generator, Inductor, writes Triton kernels (Triton is a Python-like language
for GPU kernels) that combine neighbouring elementwise operations. I read the
code it generated for a training step (job 96) to see where it stopped.

In layers 1 to 7, Inductor had fused most of the three lines, but it split them
into two kernels per tensor. Figure 1 follows the query through both. The key
goes through the same pair.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-split-kernels.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Two stacks of kernels for one query tensor on a shared time axis, read from bottom to top. In the forward pass, the first kernel reads q (64 MiB), applies RoPE and finds 1/RMS, the first half of QK norm, in 0.86 ms. The rotated q (128 MiB) goes through memory to a second kernel, which multiplies by 1/RMS, the second half of QK norm, and casts to bf16 in 0.82 ms, for 1.67 ms in total. In the backward pass, the QK norm kernel reads the gradient of the output (64 MiB) and the rotated q saved from the forward pass (128 MiB) and takes 1.59 ms. The gradient of the rotated q (128 MiB) goes through memory to the RoPE backward kernel, which takes 0.82 ms, for 2.40 ms in total."
    caption="The kernels torch.compile made for one query tensor in layers 1 to 7, read from bottom to top. Each grey panel is one kernel. Its height is the GPU time it took, and it starts where the last one ended, so the top of the stack is the total. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. QK norm divides each head vector by its root mean square (RMS), and here half of it runs in each forward kernel. The normalized query is q′, and d marks a gradient, so rotated dq is the gradient of the rotated query. Tensors of 64 MiB are bf16 and tensors of 128 MiB are float32. The boxes inside a panel aren't drawn to time. The values of 1/RMS, about 2 MiB per tensor, also pass between the two forward kernels but aren't drawn. Times are measured, as the mean per call in a profiled training step, and sizes and types are from the generated code (job 96)."
%}

The split falls in the middle of the norm. In the forward pass, the first
kernel does the whole rotation and the first half of the norm, which is finding
the scale $$1/\sqrt{\mathrm{mean}(x^2) + \epsilon}$$ for each head vector,
written 1/RMS in the figure. The second kernel only multiplies by that scale and the weight and casts to bf16,
but to do so it has to read back the whole float32 tensor that the first one
just wrote. In the backward pass, the same thing happens to the gradient of the
rotated query, and the norm kernel also reads the rotated query that the
compiler saved from the forward pass.

In layer 0, oddly, Inductor did fuse everything for both tensors into a single
kernel. I never worked out why it split the other seven layers, so I won't
claim the compiler can't do this fusion, only that it didn't here.

Together, the rotary and q/k norm kernels took 64.4 ms per step. They are the
three bars labelled rotary embedding, query/key norm forward and query/key norm
backward in Part 1's chart.

## One kernel for the queries and keys

My kernel does the whole thing in one pass each way. In the forward pass, each
program loads the queries and keys of a block of tokens in bf16, rotates and
normalizes them in float32 in registers, and writes the bf16 outputs that
attention needs, plus the one float32 scale per head vector that the backward
pass needs. The rotated float32 tensor only ever exists in registers. The
backward kernel reads the saved bf16 queries and keys and redoes the rotation
itself, so it reads 64 MiB per tensor where a saved float32 copy would be
128 MiB. Figure 2 shows the forward pass of one layer.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-fusion-bytes.gif"
    class="img-fluid"
    zoomable=true
    num=2
    alt="Animation in two panels. In the top panel, torch compiled, four kernels in turn read q, write a rotated q twice as wide, read k, write a rotated k, read both rotated tensors back and write q out and k out, reaching 768 MiB moved. In the bottom panel, fused, one kernel reads q and k and writes q out and k out, reaching 256 MiB, and the two rotated-tensor slots stay empty, labelled never written."
    caption="Bytes moved between memory and the chip in one layer's forward pass, for the query and key tensors. The sizes are real, 64 MiB per bf16 tensor and 128 MiB per float32 one, but the counter leaves out the 2 MiB per tensor of norm scales. Blocks move at the same rate in both panels, as they would for kernels limited by memory bandwidth, so the time each panel takes is proportional to its bytes. The byte counts are calculated, not measured."
%}

In the torch compiled version, each tensor is read in bf16 (64 MiB), written as
float32 (128 MiB), read back (128 MiB) and written in bf16 (64 MiB), which is
384 MiB per tensor and 768 MiB for the query and key together. The fused kernel reads
and writes each tensor once, 256 MiB in total. At Part 1's 228 GB/s, that
predicts

$$
\begin{aligned}
\frac{768 \times 2^{20} \text{ bytes}}{228 \times 10^{9} \text{ bytes/s}} &= 3.53 \text{ ms}, \\[8pt]
\frac{256 \times 2^{20} \text{ bytes}}{228 \times 10^{9} \text{ bytes/s}} &= 1.18 \text{ ms}
\end{aligned}
$$

per layer. The profiles agree. The four compiled kernels took 3.34 ms per layer
(job 96), a little under the prediction because they ran slightly faster than
a plain copy, and the final version of the fused kernel took 1.20 ms (job 160).
Figure 3 shows both.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-rope-forward.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Kernels for one layer's queries and keys on a shared time axis, read from bottom to top. Torch compiled, four kernels run one after another. RoPE and the first half of QK norm, finding 1/RMS, take 0.86 ms for q and 0.86 ms for k. The second half, multiplying by 1/RMS, takes 0.82 ms for q and 0.82 ms for k, 3.34 ms in total. Fused, one kernel does RoPE and all of QK norm for both q and k in 1.20 ms."
    caption="The forward kernels for one layer's queries and keys, before and after the fusion, read from bottom to top. Each grey panel is one kernel. Its height is the GPU time it took, and it starts where the last one ended, so the top of each stack is the total. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. The boxes inside a panel aren't drawn to time. QK norm finds 1/RMS for each head vector and multiplies by it. Torch.compile splits those two steps between kernels, and the fused kernel does both. The normalized query and key are q′ and k′. The values of 1/RMS, about 2 MiB per tensor, aren't drawn. Times are measured, as the mean per call in a profiled training step. The torch compiled ones are from layers 1 to 7 (job 96) and the fused one is from job 160."
%}

My first version was slower than it should have been, at 1.68 ms and about
180 GB/s. Under `torch.compile`, Inductor passed the norm's $$\epsilon$$ to it
as a float64, so the add, the reciprocal square root and the scaling ran in
float64 and the kernel waited on that arithmetic instead of on memory. Casting
$$\epsilon$$ to float32 inside the kernel, and reading one cos and sin table
instead of a copy per sequence, brought it to 1.20 ms and 226 GB/s.

The backward pass fuses the same way. Four kernels that took 4.81 ms per layer
became one that takes 1.78 ms (Figure 4).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-rope-backward.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="Kernels for the backward pass of one layer's queries and keys on a shared time axis, read from bottom to top. Torch compiled, the QK norm backward takes 1.59 ms for k and 1.59 ms for q, then the RoPE backward takes 0.82 ms for k and 0.82 ms for q, 4.81 ms in total. Fused, one kernel does both operations for q and k in 1.78 ms."
    caption="The backward kernels for one layer's queries and keys, read like Figure 3. d marks a gradient, so dq′ is the gradient of the normalized query. Each norm's backward also reads a tensor saved in the forward pass, which isn't drawn. The torch compiled kernels read the 128 MiB rotated tensors and the fused one reads the 64 MiB bf16 inputs. The norm scales are left out too. Times are measured, as the mean per call in a profiled training step (job 96 for torch compiled, layers 1 to 7, and job 160 for fused)."
%}

## The result

I timed 200 training steps, after 20 discarded ones, with the kernel on and
with it off, one run after the other in the same job (job 145). The step went
from 493.8 ms to 457.3 ms, which is 36.5 ms faster, and the projected run time
fell by 7.0%, from 81.0 to 75.3 minutes. The float32 epsilon and the smaller
table saved another 5.1 to 5.2 ms per step (job 160), or 1.1% of the projected
run. In kernel time, the 64.4 ms per step became 23.9 ms (job 160).

Peak memory allocated also fell, from 14.41 to 13.44 GiB (job 145). The
compiled code had saved a 128 MiB float32 rotated tensor per query and key in
layers 1 to 7 for the backward pass, and the fused kernel saves the 64 MiB bf16
input instead. The kernel also passed the correctness checks that Part 7
covers (jobs 143 and 160).

## Faster kernels don't always make a faster model

Swapping a faster kernel into a model can make the whole model slower. A kernel
can be the best one for its own operation and still not be the best for the
training step, because it also changes what the compiler can do around it.

I ran into this before writing my own kernels, when I tried the RMSNorm from
Liger Kernel 0.8.6, an open-source library of Triton kernels for LLM training. Timed alone at this
model's hidden-state shape of 64 × 1,024 × 512, its forward and backward ran
1.6 to 2.0 times as fast as the training code's norm compiled on its own
(job 91), including with the float32 input that the model actually feeds its
norms. Yet plugging it in for every RMSNorm in the model made the training
step 25.7% slower (jobs 87 and 88, 200 timed steps each). Figure 5 puts the
three comparisons on one scale.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-liger-alone-vs-step.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Paired dot chart of Liger's time divided by the compiled time. Timed alone with a bf16 input, Liger is at 0.50 (2.03 vs 4.03 ms). Alone with a float32 input, it is at 0.64 (3.71 vs 5.83 ms). For the whole training step, it is at 1.26 (634.3 vs 504.4 ms)."
    caption="Liger Kernel's RMSNorm against the training code's norm under torch.compile, as a ratio of times, so the compiled version sits at 1 and a dot left of 1 means Liger was faster. The top two rows time one norm's forward plus backward alone at shape 64 × 1,024 × 512 (job 91). The bottom row is the whole training step with Liger in place of every RMSNorm, the mean over 200 timed steps (jobs 87 and 88). The times beside each pair are measured and the ratios are calculated from them."
%}

The generated code explains why (job 108). Inductor can only fuse operations
whose code it generates, and Liger's kernel is a call it can't see inside. In
the compiled baseline, each residual-stream norm kernel also did the residual
add before the norm and the bf16 cast after it, and the norm's backward kernel
also summed and cast the incoming gradients. With Liger in place, all of that
came back as separate kernels, each another round trip through memory. Figure 6
shows where the time went in one whole training step. Liger's norms took 102 ms,
a little less than the 119 ms of fused kernels they replaced. But those fused
kernels had also been doing the adds, casts and gradient sums, which now cost
another 150 ms on their own.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p2-liger-kernels.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="Two stacked horizontal bars of GPU time in one training step. Torch compiled, 382 ms for the rest of the step and 119 ms for norms fused with their neighbours, 501 ms in total. With Liger, the same 382 ms, then 102 ms for Liger's norms and 150 ms for separate adds, casts, sums and fills, 635 ms in total."
    caption="GPU time in one whole training step, with every norm's forward and backward added up (job 108). The totals, Liger's norms and the separate kernels are measured. The split of the compiled bar is calculated, assuming the rest of the step took the same time in both."
%}

102 ms is a lot of time for normalization, but Liger's kernel isn't slow. The
model has 33 norms, two in each layer, one at the end, and one each for the
queries and keys in each layer. Every one of them works on 33.5 million float32
numbers, which is 128 MiB. The forward reads and writes that much once, and the
backward reads two such tensors and writes one. That adds up to 22.1 GB per
step, which takes 97 ms at Part 1's 228 GB/s. So Liger's kernels already ran
close to the speed of memory, and the only way to make the norms much cheaper is
to move fewer bytes. Fusing them with their neighbours does that.

Inductor can't see inside my kernel either. As far as I can tell, it escaped
the same fate because it covers the whole stretch between the projection
matrix multiplies and attention, which are library calls Inductor doesn't fuse
into anyway, so the compiler had nothing on either side to lose. The compiled
step with my kernel had no extra copy kernels around it (job 128).

So a kernel timed alone is compared with the one operation it replaces. Inside
a compiled model, it competes with everything the compiler had fused around
that operation, and only timing the whole training step shows which one wins.

The edges of my kernel were matrix multiplies, which the compiler treats as
fixed. The next post moves that edge, by doing elementwise work inside a matrix
multiply before its output is written to memory.

{% include spark-kernels-next.liquid %}
