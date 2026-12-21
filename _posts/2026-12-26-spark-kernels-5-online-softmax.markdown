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
    class="img-fluid"
    zoomable=true
    num=1
    alt="Animation of online softmax on a row of 16 toy logits split into 4 tiles of 4. Each tile is highlighted in turn. When tile 2 raises the running max from 1.20 to 2.50, the running sum bar shrinks from 2.34 to 0.64, then tile 2's terms are added to reach 2.22. Tile 3 does not change the max and adds to 3.26. Tile 4 raises the max to 3.10, the sum is rescaled by 0.549 and ends at 3.5065. A final bar computed from all 16 values at once also reads 3.5065, and the log-sum-exp is 3.10 plus ln 3.5065, which is 4.3546."
    caption="Online softmax on one row of 16 made-up logits in 4 tiles. These are toy values, not data from the model. The amber tile is the one being read, and the black line is the running max m. When a tile raises m, the grey bar (the running sum ℓ) first shrinks to match the new max, and then the tile's own terms are added. The final frame checks the result against the ordinary softmax sum over all 16 values. Every number is calculated."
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
number of rows. I wrote a backward by hand that saves the bf16 logits and each
row's log-sum-exp in the forward, then rebuilds $$p_i = e^{z_i - \mathrm{lse}}$$
in one kernel. That kernel takes 4.4 ms, and the step got 14.4 ms shorter
(job 129, 200 timed steps after 20 discarded). This is the first place where
one number per row was enough.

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
for matrix multiplies (Figure 2).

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
    path="/assets/img/posts/spark-kernels/p5-loss-kernels.webp"
    class="img-fluid"
    zoomable=true
    num=2
    alt="Three panels of stacked horizontal bars of kernel time per step, compiled against custom. Loss backward, written by hand: four elementwise kernels of 5.7, 0.1, 4.1 and 8.9 ms, 18.8 ms in all, become one 4.4 ms kernel. Head and loss forward: a 4.6 ms cuBLAS matrix multiply and a 2.1 ms log-sum-exp kernel, 6.8 ms, become a 3.7 ms Triton matrix multiply, 3.8 ms. Head and loss backward: a 4.6 ms gradient kernel and cuBLAS matrix multiplies of 3.3 and 3.1 ms, 11.1 ms, become Triton matrix multiplies of 3.9 and 3.7 ms, 7.8 ms."
    caption="Kernel time per step before and after each of the three changes to the loss. Each segment is one kernel in launch order, labelled with its time in ms. Blue kernels are matrix multiplies, and the Triton ones that also do loss work count as blue. Vermilion kernels are elementwise or reduction kernels. Compiled is the code as torch.compile built it, with cuBLAS for the matrix multiplies. In every change a vermilion kernel disappears, and in the backward the total falls even though both Triton matrix multiplies are slower than cuBLAS. Kernel times are measured in profiled steps, the top pair in jobs 96 and 99, the middle pair in job 183 and the bottom pair in jobs 183 and 188. Kernels under 0.1 ms (casts, the label shift and the join of the tiles) are drawn but too thin to see. The totals are calculated sums of the kernel times."
%}

The 3.6 ms target tested a piece that loses on its own. The whole change won
because it removed a kernel, and the head and loss backward went from 11.07 to
7.75 ms. Each of the three changes to the loss removed at least one kernel
(Figure 2).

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
    path="/assets/img/posts/spark-kernels/p5-attention-kernels.webp"
    class="img-fluid"
    zoomable=true
    num=3
    alt="Two panels of stacked horizontal bars of kernel time per step, separate kernels against fused. Forward: a 9.9 ms rotary and norm kernel and a 10.7 ms attention kernel, 20.5 ms in all, become one 17.5 ms fused kernel. Backward: library attention kernels of 10.7, 27.7 and 7.9 ms and a 19.5 ms rotary and norm backward kernel, 65.7 ms, become two fused kernels of 18.0 and 20.3 ms, 38.3 ms."
    caption="Kernel time per step for attention and the rotary and norm kernels, separate and fused, in the profiled step of job 189. Each segment is one kernel in launch order, 8 calls per step, labelled with its time in ms. In the separate version the vermilion kernels apply the rotary embedding and the RMS norm and the purple ones are the library's FlashAttention kernels. The fused kernels do both jobs and are drawn purple. The kernel times are measured. The totals and savings (3.1 ms in the forward, 27.4 ms in the backward) are calculated from them."
%}

In the profiled step (job 189), the attention, rotary and norm kernels went
from 86.3 to 55.8 ms, and most of that came out of the backward, where four
kernels became two (Figure 3). In two timed pairs
(job 190) the step got 31.9 and 31.0 ms shorter, 31.4 ms on average, which cuts
the projected run from 60.9 to 55.6 minutes, or 8.6%. The credit goes to
fusion. Online softmax is why there was a single attention kernel to fuse into.

The next post covers the long tail of smaller changes, from persistent kernels
to overlapping work, that took the step the rest of the way to 281 ms.

{% include spark-kernels-next.liquid %}
