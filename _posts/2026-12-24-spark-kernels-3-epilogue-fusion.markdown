---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 3: Epilogue Fusion"
published: false
short_title: "Epilogue Fusion"
series: spark-kernels
part: 3
layout: distill
tags: [machine-learning]
cover: kawarau_gorge.webp
cover_preview: kawarau_gorge_preview.webp
caption: Kawarau Gorge, Otago, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "A matrix multiply builds its output one tile at a time in registers. Applying the MLP's SiLU gate to each tile before it is written was the biggest single kernel win in the project."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

A matrix multiply kernel builds its output one small tile at a time, and each
finished tile sits in registers for a moment before it is written to memory.
Any elementwise operation can be applied to the tile in that moment without
moving a single extra byte. This is called epilogue fusion, and doing it for
the SiLU gate of the MLP was the biggest single kernel win of the project. It
took 41.1 ms off a 458 ms training step and 10.3% off the projected run time.

Part 2 fused elementwise kernels with each other. This post fuses one into the
matrix multiply that feeds it, which means writing that matrix multiply
ourselves in Triton so we can put our own code in its epilogue.

{% include spark-kernels-series.liquid %}

## How a matrix multiply kernel works

To compute $$C = AB$$, with $$A$$ of shape $$M \times K$$ and $$B$$ of shape
$$K \times N$$, a GPU kernel splits $$C$$ into tiles and launches one program
per tile. Each program owns a block of $$C$$, say 128 rows by 64 columns. It
keeps a running sum for that block in registers, which are the fastest storage
on the chip, and walks along the shared dimension $$K$$ in steps. At each step
it loads a 128 × 32 slice of $$A$$ and a 32 × 64 slice of $$B$$ and adds their
product into the running sum. When the walk ends, the running sum is the
finished tile, and the program writes it to memory. Figure 1 follows one
program through this.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-matmul.gif"
    class="img-fluid"
    zoomable=true
    num=1
    alt="Animation of C = AB with A to the left of C and B above it. One tile of C is outlined, along with the rows of A and the columns of B it needs. Over 8 steps, one slice of A and one slice of B light up, and in a box labelled Registers of one program their product is added to a running sum that gets darker. The finished tile is rounded to bf16, an orange arrow carries it into C, and then all the other tiles of C fill in."
    caption="One program of a matrix multiply kernel. It needs only the rows of A and columns of B that line up with its tile. Each step multiplies one slice of each and adds the product to a running sum in registers, drawn darker as it fills. C is written once, at the end. The 8 steps and the 4 × 5 grid of tiles are illustrative."
%}

Everything after the loop and before that write is called the **epilogue**. In
a plain matrix multiply, the epilogue only rounds the float32 running sum to
bf16. However, the program could do anything elementwise to the tile at that
point, like adding a bias, applying an activation, or multiplying by a second
tile it computed alongside the first. The tile is already in registers, so this
extra work costs a few instructions and no memory traffic.

## The SwiGLU MLP

The MLP in each layer is a SwiGLU block. Its input $$x$$ is the normalized
hidden state, 65,536 tokens by 512 in bf16, and it computes

$$
g = x W_{\mathrm{gate}}, \qquad u = x W_{\mathrm{up}}, \qquad h = \mathrm{silu}(g) \odot u,
$$

where $$W_{\mathrm{gate}}$$ and $$W_{\mathrm{up}}$$ are 512 × 1,792 weights,
$$\mathrm{silu}(z) = z\,\sigma(z)$$ with $$\sigma$$ the logistic sigmoid, and
$$\odot$$ is elementwise multiplication. I'll call $$g$$ and $$u$$ the gate and
up pre-activations. The down projection then maps $$h$$ back to width 512.

Each of $$g$$, $$u$$ and $$h$$ holds 65,536 × 1,792 bf16 values, which is
$$65536 \times 1792 \times 2 = 234{,}881{,}024$$ bytes, or 224 MiB. That's 3.5
times the size of $$x$$. The compiled trainer runs the MLP's forward as the four
kernels in Figure 2.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-swiglu.webp"
    class="img-fluid"
    zoomable=true
    num=2
    alt="Diagram of the MLP, read from bottom to top. The input x, 64 MiB, goes to two matrix multiplies side by side, x W_gate and x W_up, 2.01 ms each. Their outputs g and u, 224 MiB each, go into the SiLU gate, 2.92 ms, which writes h, 224 MiB. The down projection, 1.83 ms, turns h into the 64 MiB output. A dashed box around the first three kernels says this post makes them one kernel."
    caption="The forward pass of one MLP, from bottom to top. Each box is one kernel and its height is the time it took, the mean per call in a profiled step (job 96). Each arrow is a tensor written to memory and read back. Blue boxes are matrix multiplies and the orange one is elementwise. The gate and up multiplies are drawn side by side, but the GPU runs them one after the other. The casts of the weights to bf16, about 0.03 ms each, are left out."
%}

The SiLU gate does the least arithmetic of the four and takes the longest. It
reads $$g$$ and $$u$$ back from memory and writes $$h$$, about 705 MB in total,
in 2.92 ms. That works out to 241 GB/s, which is copy speed. The kernel was
already as fast as the memory allows, so the only way to make it faster was to
get rid of the round trip.

## Fusing the gate into the epilogue

In the fused kernel, each program computes one 128 × 64 tile of $$g$$ and the
tile of $$u$$ at the same rows and columns. Both tiles need the same rows of
$$x$$, so each step of the loop loads one slice of $$x$$, multiplies it by a
slice of each weight, and updates two running sums. With $$K = 512$$ and steps
of 32, the loop runs 16 times. The epilogue then computes
$$\mathrm{silu}(g) \odot u$$ on the two tiles and writes only $$h$$. An MLP
call launches $$512 \times 28 = 14{,}336$$ such programs, since
$$65536 / 128 = 512$$ and $$1792 / 64 = 28$$.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-epilogue.gif"
    class="img-fluid"
    zoomable=true
    num=3
    alt="Animation of one program of the fused kernel. A row strip of x and column strips of W_gate and W_up are each split into 16 slices along K. Step by step, one slice of each is highlighted and two tiles labelled g and u, inside a dashed box labelled Registers, get darker. Then arrows from g and u point to a new tile h between them, and an orange arrow carries h down into a band labelled Memory."
    caption="One program of the fused gate and up kernel. Over the 16 steps of the K loop (K = 512 in steps of 32, as in the real kernel), a slice of x and a slice of each weight are multiplied into two tiles held in registers, drawn darker as they accumulate. The epilogue computes h = silu(g) · u, and only h is written to memory. The drawn sizes are illustrative. This is the kernel without gradients. In training it also stored g and u, as explained below."
%}

In training the picture needs one correction. The backward pass needs $$g$$ and
$$u$$ to compute the gate's gradients, so the version I measured also stored
both pre-activations, side by side in one buffer, next to $$h$$. It still skips
reading $$g$$ and $$u$$ back, but it writes as much as the separate kernels
did. Part 4 is about not storing them at all, by recomputing them in the
backward pass. In evaluation nothing needs them later, so there the kernel
writes $$h$$ alone.

The backward pass gets the same treatment. The gradient of the loss with
respect to $$h$$, which I'll write $$\mathrm{d}h$$, comes from a matrix
multiply of the MLP's output gradient with the down projection weight. The
fused backward kernel computes a tile of $$\mathrm{d}h$$ in its loop, loads the
matching tiles of $$g$$ and $$u$$ in its epilogue, and applies the derivative
of the gate there,

$$
\mathrm{d}g = \mathrm{d}h \odot u \odot \mathrm{silu}'(g), \qquad
\mathrm{d}u = \mathrm{d}h \odot \mathrm{silu}(g),
$$

where $$\mathrm{silu}'$$ is the derivative of silu. So $$\mathrm{d}h$$ never
goes to memory either.

## Counting the bytes

We can estimate the saving by counting reads and writes of the 224 MiB tensors,
leaving out $$x$$ and the weights, which are smaller and read either way.

In the training forward pass, the separate kernels write $$g$$ and $$u$$, read
them back and write $$h$$, which is five tensors or 1,120 MiB. The fused kernel
writes $$g$$, $$u$$ and $$h$$, three tensors or 672 MiB. In the backward pass,
the separate path writes $$\mathrm{d}h$$ from a matrix multiply, and then a
gate kernel reads $$\mathrm{d}h$$, $$g$$ and $$u$$ and writes $$\mathrm{d}g$$
and $$\mathrm{d}u$$, which is six tensors. The fused kernel never writes or
reads $$\mathrm{d}h$$, so it moves four.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-bytes.webp"
    class="img-fluid"
    zoomable=true
    num=4
    alt="Grouped horizontal bar chart of MiB read plus written per MLP layer. Forward in training, separate kernels 1,120 and fused 672. Forward in evaluation, separate 1,120 and fused 224. Backward, separate 1,344 and fused 896."
    caption="Calculated memory traffic on the 224 MiB tensors (g, u, h and their gradients) for one MLP layer, with separate kernels (grey) and the fused kernels (green). Each bar is a whole number of 224 MiB tensors. Reads of x and of the weights are not counted. The evaluation row assumes the separate path runs the same three kernels as in training."
%}

The forward and backward passes each save two tensors, so 896 MiB per layer. Over 8 layers that's
7,168 MiB per step, and at Part 1's 228 GB/s it would take

$$
\frac{7168 \times 2^{20}\ \text{bytes}}{228 \times 10^{9}\ \text{bytes/s}} \approx 33\ \text{ms}.
$$

I did this arithmetic after seeing the result, so it's a check rather than a
prediction. It also assumes the fused matrix multiply is as fast as cuBLAS,
which roughly holds. Timed alone, the fused forward kernel took 1.02 to 1.09
times as long as a cuBLAS matrix multiply of the same size with no gate (jobs
104 and 119).

## The result

In the full compiled trainer, timing 200 steps after 20 warmup steps, turning
on the fused kernels took the step from 458.45 ms to 417.38 ms, 41.1 ms less
(job 155). That's more than the 33 ms the bytes account for. The same change
also rearranged the gradient matrix multiplies around the fused kernels, and I
didn't measure how the remaining 8 ms splits. In the kernel repo's table of
projected run times (9,375 steps plus 100 evaluations), the change
took the projection from 74.52 to 66.85 minutes, 10.3% less. No other single
kernel change in the project saved as much.

Evaluation, where the kernel writes $$h$$ alone, got faster too. One compiled
pass over the validation split went from 2.62 s to 2.05 s (job 155).

## The same idea in two smaller places

The query, key and value projections of attention all multiply the same
normalized input by a 512 × 512 weight. Merging the three weights into one
512 × 1,536 matrix turns them into one matrix multiply. Here the saving comes
from the K loop rather than the epilogue, though it rests on the same fact that
a running sum in registers can do work that would otherwise go through memory.
Most of the gain came in the backward pass, where the gradient with respect to
the input is a sum of three products,

$$
\mathrm{d}x = \mathrm{d}q\, W_q^{\top} + \mathrm{d}k\, W_k^{\top} + \mathrm{d}v\, W_v^{\top}.
$$

With the merged weight this is a single matrix multiply with $$K = 1{,}536$$,
so the three products are added inside the K loop. The step got 10.3 ms
faster, averaged over two pairs of runs (job 163), and the projected run time
dropped 2.7%. Figure 5 shows where the profile changed. Most of the saving was
in the backward matrix multiplies and in the normalization backward that
receives $$\mathrm{d}x$$, which now reads a single gradient. Against that, the
merged path needs the query, key and value gradients in one buffer, and copying
the value gradient into it cost 4.9 ms.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-qkv-profile.webp"
    class="img-fluid"
    zoomable=true
    num=5
    alt="Horizontal waterfall chart of the change in GPU time per step from merging the query, key and value projections. Backward matmuls minus 7.91 ms, normalization backward minus 5.73 ms, value gradient copy plus 4.85 ms, forward matmuls minus 1.05 ms, other kernels plus 0.19 ms, ending at a total of minus 9.65 ms for all GPU kernels."
    caption="Measured change in GPU kernel time per step from merging the query, key and value projections, from two profiles of 3 steps each (job 162 with the merge, job 163 without it). Each bar starts where the one above it ends. Blue bars are matrix multiplies and vermilion bars are memory-bound kernels. The normalization backward bar covers all compiler-generated backward kernels, most of which is the normalization backward. The value gradient copy is the extra time of the merged rotary backward kernel. Other kernels is the remainder, calculated as the total minus the four bars above it. The 9.65 ms total is kernel time in these profiles, which is why it differs from the 10.3 ms of step time saved in the paired runs."
%}

Much later, when a step took about 307 ms, I folded the residual add and the
next layer's RMSNorm into the epilogue of the down projection. RMSNorm divides
each row by its root mean square, so it needs the whole 512-wide row. That
works because each program's tile here is 32 rows by all 512 columns. The
epilogue adds the MLP output to the residual stream, computes each row's RMS,
and writes both the updated residual and the normalized row the next layer
needs. It runs at the seven boundaries between layers. Averaged over two seeds, the step went from 307.32 ms to 304.44 ms
(jobs 387 and 388), and the projected run time dropped 0.94%. The tensors at
this boundary are 512 wide, under a third of the MLP's 1,792, so there are
fewer bytes to save.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-three-fusions.webp"
    class="img-fluid"
    zoomable=true
    num=6
    alt="Horizontal bar chart of step time saved. SiLU gate in the MLP 41.1 ms, with a dashed line at 33 ms labelled calculated from bytes. Merged query, key and value 10.3 ms. Residual add and RMSNorm 2.9 ms. Dots on the bar ends mark individual paired runs."
    caption="Measured step time saved by each fusion in this post, from timing the trainer with and without it in the same job. Bars are means and dots are the individual pairs, one pair for the gate (job 155), two for the merged projection (job 163) and one per seed for the residual add and RMSNorm (jobs 387 and 388). They were measured at different points in the project, when a step took about 458, 410 and 307 ms. The dashed line is the calculated 33 ms from counting the gate's bytes."
%}

Figure 6 puts the three changes side by side. The gate fusion saved about four
times as much step time as the next one. All three changes follow one rule. Whenever a matrix multiply's output goes
straight into elementwise work, or into a reduction over rows the tile already
holds, that work can happen in registers and the intermediate never touches
memory. In training, the gated MLP still had to store $$g$$ and $$u$$ for the
backward pass, and Part 4 looks at recomputing them instead.

{% include spark-kernels-next.liquid %}
