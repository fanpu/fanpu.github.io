---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 5: Online Softmax for Cross-Entropy and Attention"
published: false
short_title: "Online Softmax for Cross-Entropy and Attention"
series: spark-kernels
part: 5
layout: distill
tags: [machine-learning]
cover: lake_tekapo_snow_sun.webp
cover_preview: lake_tekapo_snow_sun_preview.webp
caption: Lake Tekapo, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "How a running max and a running sum let a kernel compute a softmax one tile at a time, and how that paid off in the loss and in attention on the DGX Spark."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

A softmax needs the maximum and the sum of exponentials over a whole row, which
makes it look like the whole row has to sit in memory first. Online softmax
gets around this. A kernel keeps a running max and a running sum, folds in the
row one tile at a time, and rescales the sum whenever the max goes up. At the
end it has one number per row, the log-sum-exp, and that number is enough to
rebuild any probability in the row later.

In this model the trick paid off twice. In the loss, it let the output head
compute the loss while the logits were still on the chip, and let the backward
rebuild the gradient on the fly instead of writing it. Those two changes
saved about 6.6 ms per step between them. In attention, PyTorch's kernel already used it, so the
gain came from somewhere else. Because the attention kernel already walks the
keys one tile at a time, it was a natural place to apply the rotary embedding
and the query/key norm as each tile loads, and that saved 31.4 ms per step.

{% include spark-kernels-series.liquid %}

## The recurrence

For a row of logits $$z_1, \dots, z_N$$, the softmax probability of entry $$i$$
is $$p_i = e^{z_i} / \sum_j e^{z_j}$$. Computing $$e^{z_j}$$ directly overflows
for large logits, so every real implementation subtracts the row's max $$m$$
first and works with

$$
\begin{aligned}
\ell &= \sum_{j=1}^{N} e^{z_j - m}, \\
\mathrm{lse} &= \log \sum_{j=1}^{N} e^{z_j} = m + \log \ell, \\
p_i &= e^{z_i - \mathrm{lse}}.
\end{aligned}
$$

Here $$\ell$$ is the sum of exponentials and $$\mathrm{lse}$$ is the row's
log-sum-exp. Written this way, the softmax needs two passes over the row, one
to find $$m$$ and one to sum. A kernel, though, sees the row one **tile** at a
time, where a tile is the block of values one GPU program holds in its
registers at once.

Online softmax starts with $$m = -\infty$$ and $$\ell = 0$$, and updates both
as each tile arrives,

$$
\begin{aligned}
m_{\text{new}} &= \max\Big(m, \max_{j \in \text{tile}} z_j\Big), \\
\ell_{\text{new}} &= \ell \, e^{m - m_{\text{new}}} + \sum_{j \in \text{tile}} e^{z_j - m_{\text{new}}}.
\end{aligned}
$$

The first term is the whole trick. Every term already in $$\ell$$ was computed
as $$e^{z_j - m}$$ with the old max. Multiplying by $$e^{m - m_{\text{new}}}$$
turns each one into $$e^{z_j - m_{\text{new}}}$$, as if we had known the new max
all along. If the max didn't change, the factor is 1. After the last tile,
$$m$$ and $$\ell$$ are exactly the max and the sum that two passes would give.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-online-softmax.gif"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Animation of online softmax on a row of 16 toy logits split into 4 tiles of 4. Each tile is highlighted in turn. When tile 2 raises the running max from 1.2 to 2.5, the running sum bar shrinks from 2.34 to 0.64, then tile 2's terms are added to reach 2.22. Tile 3 does not change the max and adds to 3.26. Tile 4 raises the max to 3.1, the sum is rescaled by 0.549 and ends at 3.5065. A final bar computed from all 16 values at once also reads 3.5065, and the log-sum-exp is 3.1 plus ln 3.5065, which is 4.3546."
    caption="Online softmax on one row of 16 made-up logits in 4 tiles. These are toy values, not data from the model. The yellow tile is the one being read, and the black line is the running max m. When a tile raises m, the grey bar (the running sum ℓ) first shrinks to match the new max, and then the tile's own terms are added. The final frame checks the result against the ordinary softmax sum over all 16 values. Every number is calculated."
%}

The same rule also merges two partial results computed separately. If one
program has $$(m_a, \ell_a)$$ for half a row and another has $$(m_b, \ell_b)$$
for the other half, then $$m = \max(m_a, m_b)$$ and
$$\ell = \ell_a e^{m_a - m} + \ell_b e^{m_b - m}$$. The loss kernel below uses
this version.

## The loss

The output head multiplies the final hidden states, 65,536 × 512, by the
512 × 4,096 head weight to get the logits. In bf16 the logits take
$$65{,}536 \times 4{,}096 \times 2$$ bytes, which is 512 MiB. Cross-entropy
then needs only two numbers from each row, its log-sum-exp and the logit of
the correct next token $$y$$, since the loss for a row is
$$\mathrm{lse} - z_y$$. The log-sum-exp of all 65,536 rows in float32 is
256 KiB.

The first change I made to the loss didn't need the trick at all, because the
compiler had already used it. `torch.compile` turned the
forward into one online-softmax reduction over the logits, at 2.0 ms per step.
All the waste was in the backward, which took 18.8 ms in four kernels to form
the gradient of the logits, $$p - \mathrm{onehot}(y)$$, scaled by one over the
number of rows. I replaced it with my own backward, which saves the bf16 logits and each
row's log-sum-exp in the forward and then rebuilds $$p_i = e^{z_i - \mathrm{lse}}$$
in one kernel. That kernel takes 4.4 ms, and the step got 14.4 ms shorter
(job 129, 200 timed steps after 20 discarded). This is the first place where
one number per row was enough. Figure 2 shows the backward before and after.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-loss-backward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Kernels for the loss backward on a shared time axis, read from bottom to top. Torch compiled, a kernel fills a logits-sized buffer with zeros in 5.65 ms, a 0.08 ms kernel puts in the targets, a third sums each row in 4.13 ms, and a fourth reads the logits and computes softmax minus target in 8.93 ms, 18.79 ms and 4,093 MiB moved in total. Fused, one kernel reads the targets and logits and computes softmax minus target in 4.41 ms and 1,024 MiB."
    caption="The kernels for the loss's backward pass, before and after fusing its four kernels into one, read from bottom to top. Each grey panel is one kernel. Its height is the GPU time it took, and it starts where the last one ended, so the top of each stack is the total. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. The boxes inside a panel aren't drawn to time. The black line is a kernel too short for a panel, which puts the targets into the zeroed buffer. d logits is the gradient of the logits. The MiB in each heading is everything the kernels read and wrote, calculated from the tensor sizes. The dimensions at the bottom are tokens × vocabulary size. The targets are too small to count, and the saved log-sum-exp, which is 256 KiB, is left out. Times are measured per training step (jobs 96 and 99)."
%}

The second change moved the forward into the output head's matrix multiply. A
kernel I wrote in Triton, a Python language for GPU kernels, computes the logits 256 columns at a time. While each
tile is still in registers, it writes the tile's row max and sum of
exponentials, and the tile that holds a row's correct token also writes that
logit. Each row has $$4{,}096 / 256 = 16$$ tiles, and a small reduction merges
their 16 pairs into the log-sum-exp with the rule above. In training the kernel
still writes the logits, since the backward needs them, but nothing reads them
back in the forward any more. That removed the separate log-sum-exp kernel,
which took 2.1 ms (job 183). Reading 512 MiB at Part 1's 228 GB/s takes
2.4 ms, so that kernel's time was about the cost of reading the logits once. Evaluation needs no backward, so there
the kernel never writes the logits at all. In three back-to-back pairs the
step got 2.96 to 3.76 ms shorter and each evaluation 0.045 to 0.059 s shorter
(job 183). Part of the forward saving came from the Triton matrix multiply
itself, which ran faster than cuBLAS, the NVIDIA library that PyTorch calls
for matrix multiplies (Figure 3).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-head-forward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Kernels for the output head and loss forward on a shared time axis, read from bottom to top. Torch compiled, a 0.07 ms cast, the head's matrix multiply at 4.65 ms, a log-sum-exp kernel that reads the logits back at 2.08 ms and a 0.03 ms label shift, 6.83 ms and 1,088 MiB moved in total. Fused, one kernel does the matrix multiply and the log-sum-exp and also writes the logits in 3.72 ms, between a 0.07 ms cast and a 0.06 ms join of the tiles, 3.85 ms and 576 MiB in total."
    caption="The kernels for the output head and the loss's forward pass, read like Figure 2. The black bars are kernels too short for a panel. They are a cast (0.07 ms) at the bottom, and at the top the label shift (0.03 ms) or the small reduction that joins the 16 tiles of each row (0.06 ms). The torch compiled version also saves its logits for the backward pass, which isn't drawn. The totals leave out the weights. Times are measured per training step (job 183)."
%}

The backward half had a false start. The plan was to make the head's two
backward matrix multiplies rebuild $$p - \mathrm{onehot}(y)$$ from the stored
logits and log-sum-exp as they load them, so the 512 MiB gradient of the logits
would never be written. Before building it, I set a target that a plain Triton
matrix multiply at the weight-gradient shape had to run in 3.6 ms or less in
the model, where cuBLAS took about 3.39 ms. It took 3.617 ms per call, so I
dropped the backward half. When I came back to it, I measured the whole
backward instead of one matrix multiply. The two Triton matrix multiplies are
still slower than cuBLAS, but they replace the kernel that wrote the gradient,
and two timed pairs saved 2.77 and 3.53 ms per step (job 187).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-head-backward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="Kernels for the output head and loss backward on a shared time axis, read from bottom to top. Torch compiled, one kernel reads the logits and writes softmax minus target in 4.56 ms, then two matrix multiplies read it, 3.33 ms for the weight gradient and 3.14 ms for the input gradient, and a last kernel takes 0.04 ms, 11.07 ms and 2,176 MiB moved in total. Fused, each matrix multiply computes softmax minus target itself, 3.94 ms for the weight gradient and 3.73 ms for the input gradient, and a last kernel takes 0.08 ms, 7.75 ms and 1,152 MiB in total."
    caption="The kernels for the backward pass of the output head and the loss, read like Figure 2. The torch compiled version already uses the fused loss backward from Figure 2. dW is the gradient of the head weight and dx is the gradient of the final hidden states. The black lines are short kernels that finish the weight gradient. The saved x, 64 MiB, isn't drawn, but the totals count it because the weight gradient reads it. The weights, dW and the log-sum-exp are left out of both. Times are measured per training step (job 183 for torch compiled, job 188 for fused)."
%}

The 3.6 ms target tested a piece that loses on its own. The whole change won
because it removed a kernel, and the head and loss backward went from 11.07 to
7.75 ms. Each of the three changes to the loss removed at least one kernel
(Figures 2 to 4).

## Attention

Attention has the same shape of problem, with one softmax per query over the
keys. The score matrix for one layer is 64 sequences × 8 heads × 1,024 queries
× 1,024 keys, which is 1 GiB in bf16. Here I have to be honest about the
baseline. PyTorch's default attention backend is FlashAttention, which walks
the keys one tile at a time with a running max and sum for each query row, so
the baseline never wrote that matrix. Online softmax saved nothing here that
the library hadn't already saved.

What it did give is a kernel that already pulls every key tile into registers
on its way through the softmax. In
the baseline, a separate kernel applied the rotary embedding and the RMS norm
to the queries and keys and wrote them to memory, and then the library's
attention read them back. My fused attention kernel reads the raw output of the
query, key and value projection instead, normalizes and rotates each query
tile once and each key tile as it loads, and then runs the same running max
and sum. The two backward kernels apply the rotary and norm backward before
they write their gradients, and replace four kernels (three from the library
plus the rotary and norm backward).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-attention-forward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Kernels for one layer's attention forward on a shared time axis, read from bottom to top. Separate, RoPE and QK norm take 1.23 ms, then attention takes 1.33 ms, 2.57 ms in total. Fused, one kernel does both in 2.18 ms."
    caption="One layer's attention forward with separate kernels and with one fused kernel, read like Figure 2. RoPE is the rotary embedding, QK norm is the RMS norm of the queries and keys, and o is the attention output. The separate attention kernel is the library's FlashAttention. The tensors that the forward saves for the backward pass are left out. Times are measured, as the mean per call in a profiled training step with 8 calls, one per layer (job 189)."
%}

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p5-attention-backward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="Kernels for one layer's attention backward on a shared time axis, read from bottom to top. Separate, a kernel for the row sums of o times do takes 1.33 ms, the attention backward 3.46 ms, a cast of dq 0.99 ms, and the RoPE and norm backward with a copy of dv 2.43 ms, 8.22 ms in total. Fused, the first kernel does the row sums, dq and its RoPE and norm backward in 2.25 ms, and the second does dk, dv and the RoPE and norm backward for dk in 2.54 ms, 4.79 ms in total."
    caption="One layer's attention backward, read like Figure 2. do is the gradient of the attention output. In the separate version, the first three kernels are the library's and the last is the rotary and norm backward. The saved q, k and v that these kernels also read are left out. Times are measured, as the mean per call in a profiled training step with 8 calls, one per layer (job 189)."
%}

In the profiled step (job 189), the attention, rotary and norm kernels went
from 86.3 to 55.8 ms, and most of that came out of the backward, where four
kernels became two (Figure 6). In two timed pairs
(job 190) the step got 31.9 and 31.0 ms shorter, 31.4 ms on average, which cuts
the projected run from 60.9 to 55.6 minutes, or 8.6%. The credit goes to
fusion. Online softmax is why there was a single attention kernel to fuse into.

The next post covers the long tail of smaller changes, from persistent kernels
to overlapping work, that took the step the rest of the way to 281 ms.

{% include spark-kernels-next.liquid %}
