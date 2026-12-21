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
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Animation of C = AB with A to the left of C and B above it. One tile of C is outlined, along with the rows of A and the columns of B it needs. Over 8 steps, one slice of A and one slice of B light up, and in a box labelled Registers of one program their product is added to a running sum that gets darker. The finished tile is rounded to bf16, an arrow carries it into C, and then all the other tiles of C fill in."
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
times the size of $$x$$. Figure 2 shows how the pieces connect.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-swiglu.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Diagram of the MLP, read from bottom to top. The input x, 64 MiB, goes to two linear layers side by side, gate and up. The gate's output g, 224 MiB, goes through SiLU and is multiplied elementwise by the up projection's output u, 224 MiB. The product h, 224 MiB, goes through the down projection to give the output y, 64 MiB."
    caption="The forward pass of one MLP, from bottom to top. Blue boxes are matrix multiplies, the orange one is elementwise and ⊙ is an elementwise product. Under each size are the tensor's dimensions, tokens × width. The sizes are calculated for the 65,536 tokens of a training step in bf16."
%}

The torch compiled trainer runs this as four kernels. The gate and up multiplies
take 2.01 ms each, the SiLU and the product together take 2.92 ms, and the down
projection takes 1.83 ms (job 96).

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
$$\mathrm{silu}(g) \odot u$$ on the two tiles and writes the result. An MLP
call launches $$512 \times 28 = 14{,}336$$ such programs, since
$$65536 / 128 = 512$$ and $$1792 / 64 = 28$$.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-epilogue.gif"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Animation of one program of the fused kernel. A row strip of x and column strips of W_gate and W_up are each split into 16 slices along K. Step by step, one slice of each is highlighted and two tiles labelled g and u, inside a panel labelled Registers, get darker. Then arrows from g and u point to a new tile h between them, and more arrows carry g, h and u down into a band labelled Memory."
    caption="One program of the fused gate and up kernel. Over the 16 steps of the K loop (K = 512 in steps of 32, as in the real kernel), a slice of x and a slice of each weight are multiplied into two tiles held in registers, drawn darker as they accumulate. The epilogue computes h = silu(g) · u, and then all three tiles are written to memory. The drawn sizes are illustrative."
%}

The kernel stores $$g$$ and $$u$$ because the backward pass needs them for the
gate's gradients. So it writes as much as the separate kernels did, and what it
saves is reading $$g$$ and $$u$$ back to compute $$h$$. In evaluation there is no
backward pass, so it writes $$h$$ alone. Part 4 gets rid of the two writes in
training too, by recomputing $$g$$ and $$u$$ in the backward pass.

## The backward pass

The backward pass gets the same treatment. I'll write $$y = h W_{\mathrm{down}}$$
for the MLP's output, and $$\mathrm{d}y$$ for the gradient of the loss with
respect to $$y$$, and the same for the other tensors. The gradient arrives as
$$\mathrm{d}y$$ and works its way back to $$g$$ and $$u$$ in two stages. The
first is a matrix multiply and the second is elementwise,

$$
\begin{aligned}
\mathrm{d}h &= \mathrm{d}y\, W_{\mathrm{down}}^{\top}, \\
\mathrm{d}g &= \mathrm{d}h \odot u \odot \mathrm{silu}'(g), \\
\mathrm{d}u &= \mathrm{d}h \odot \mathrm{silu}(g),
\end{aligned}
$$

where the derivative of silu is

$$
\mathrm{silu}'(z) = \sigma(z)\,\bigl(1 + z\,(1 - \sigma(z))\bigr).
$$

That's the same shape as the forward pass, a matrix multiply feeding elementwise
work, so it fuses the same way. The loop builds a tile of $$\mathrm{d}h$$, and
the epilogue turns it into tiles of $$\mathrm{d}g$$ and $$\mathrm{d}u$$. The
epilogue also has to read $$g$$ and $$u$$ from memory, where the forward pass
left them.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-epilogue-bwd.gif"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="Animation of one program of the fused backward kernel, with a Memory panel on the left and a Registers panel on the right. Memory holds a row strip of dy, a column strip of W_down transposed, and tiles of g and u saved by the forward pass. Over 8 steps, one slice of each strip is read and a dh tile in registers gets darker. Then g and u are read into registers, dg and du are computed from them and dh, and dg and du are written to memory. The dh tile is dropped."
    caption="One program of the fused backward kernel. Arrows between the two panels are memory traffic. The K loop reads slices of dy and of the down projection weight (K = 512 in steps of 64, so 8 steps), and the epilogue reads the g and u tiles. Only dg and du are written. The drawn sizes are illustrative."
%}

The remaining gradients are matrix multiplies with no elementwise work to
absorb, so they stay as separate kernels,

$$
\begin{aligned}
\mathrm{d}x &= \mathrm{d}g\, W_{\mathrm{gate}}^{\top} + \mathrm{d}u\, W_{\mathrm{up}}^{\top}, &
\mathrm{d}W_{\mathrm{down}} &= h^{\top} \mathrm{d}y, \\
\mathrm{d}W_{\mathrm{gate}} &= x^{\top} \mathrm{d}g, &
\mathrm{d}W_{\mathrm{up}} &= x^{\top} \mathrm{d}u.
\end{aligned}
$$

## Counting the bytes

We can estimate the saving by counting reads and writes of the 224 MiB tensors,
leaving out $$x$$, $$\mathrm{d}y$$ and the weights, which are smaller and read
either way.

Figure 5 lists every one of those reads and writes. In the training forward
pass, fusing removes the two reads of $$g$$ and $$u$$. In the backward pass it
removes the write and the read of $$\mathrm{d}h$$.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-bytes.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Rows of blocks, one block per read or write of a 224 MiB tensor in one MLP layer. Forward in training, separate kernels write g, write u, read g, read u and write h, 1,120 MiB, and the fused kernel keeps write g, write u and write h, 672 MiB. Forward in evaluation, the same five for separate kernels and only write h for the fused kernel, 224 MiB. Backward, separate kernels write dh, read dh, read g, read u, write dg and write du, 1,344 MiB, and the fused kernel drops the write and read of dh, 896 MiB."
    caption="Calculated memory traffic on the 224 MiB tensors for one MLP layer. Each block is one tensor read (light) or written (dark), and a dashed outline is a transfer the fused kernel no longer makes. Reads of x, dy and the weights are not counted. The evaluation rows assume the separate path runs the same three kernels as in training."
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

Turning on the two fused kernels made the full compiled trainer 41.1 ms faster
per step, and evaluation, where the kernel writes $$h$$ alone, sped up by more
in relative terms.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-result.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="Three pairs of bars, separate kernels against fused. Training step 458 to 417 ms, 9% less. Evaluation pass 2.62 to 2.05 s, 22% less. Projected full run 74.52 to 66.85 minutes, 10% less."
    caption="The trainer with the separate kernels (grey) and the fused ones (green). The training step (200 timed steps after 20 warmup steps) and one compiled pass over the validation split are measured (job 155). The full run is a projection from measured times, for 9,375 steps plus 100 evaluations. Each panel has its own units and starts at zero."
%}

Figures 7 and 8 show where the time went, kernel by kernel. The fused forward kernel
takes 4.60 ms, against 6.93 ms for the three kernels it replaces, and the
backward one takes 4.66 ms against 6.90 ms.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-gate-forward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=7
    alt="Kernels for one MLP's forward pass on a shared time axis, read from bottom to top. Torch compiled, the gate multiply takes 2.01 ms, the up multiply 2.01 ms, the SiLU and product 2.92 ms and the down projection 1.83 ms, 8.76 ms and 1,536 MiB moved in total. Fused, one kernel does the gate and up multiplies, the SiLU and the product in 4.60 ms, and the down projection takes 1.83 ms, 6.44 ms and 1,024 MiB in total. In both, g and u are also saved for the backward pass."
    caption="The forward kernels of one MLP before and after fusing the gate, read from bottom to top. Each grey panel is one kernel. Its height is the GPU time it took, and it starts where the last one ended, so the top of each stack is the total. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. The boxes inside a panel aren't drawn to time. The lines marked saved are g and u, which both versions keep in memory for the backward pass. Each is written once, so in the torch compiled version the SiLU kernel reads the same copy that is saved. The backward pass also needs x and h, which aren't marked. The MiB in each heading is everything the kernels read and wrote, calculated from the tensor sizes without the weights. The dimensions at the bottom are tokens × width. Times are measured, as the mean per call in a profiled training step (job 96 for torch compiled, job 155 for fused). The down projection didn't change, so both columns use its time from job 96."
%}

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-gate-backward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=8
    alt="Kernels for one MLP's gate backward on a shared time axis, read from bottom to top. Torch compiled, the multiply by the transposed down weight takes 2.02 ms and writes dh, then the gate backward reads g, u and dh and writes dg and du in 4.88 ms, 6.90 ms and 1,408 MiB moved in total. Fused, one kernel does both in 4.66 ms and 960 MiB."
    caption="The backward kernels that turn dy, the gradient of the MLP's output, into dg and du, read like Figure 7. Linear down with a T is the multiply by the transposed down weight. The matrix multiplies for the weight gradients and for dx are left out. Times are measured, as the mean per call in a profiled training step (job 96 for torch compiled, job 155 for fused)."
%}

That's about 4.6 ms per layer, or 36.5 ms over 8 layers, close to the 33 ms the
bytes account for. The same change also rearranged the gradient matrix
multiplies around the fused kernels, and I didn't measure how the rest of the
41.1 ms splits. No other single kernel change in the project saved as much.

## Another epilogue fusion, the residual add and RMSNorm

Much later, when a step took about 307 ms, I folded the residual add and the
next layer's RMSNorm into the epilogue of the down projection. RMSNorm divides
each row by its root mean square, so it needs the whole 512-wide row. That
works because each program's tile here is 32 rows by all 512 columns. The
epilogue adds the MLP output to the residual stream, computes each row's RMS,
and writes both the updated residual and the normalized row the next layer
needs. It runs at the seven boundaries between layers (Figure 9).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-residual-kernels.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=9
    alt="Kernels at one boundary between layers on a shared time axis, read from bottom to top. Torch compiled, the down projection takes 1.48 ms and writes y, 64 MiB, then a second kernel adds the 128 MiB residual and applies RMSNorm in 1.80 ms, 3.28 ms and 672 MiB moved in total. Fused, one kernel does all three in 2.95 ms and 544 MiB. Both versions write the new residual and the normalized output."
    caption="The kernels at one boundary between layers, before and after the fusion, read like Figure 7. The only transfer that disappears is y, which was written once and read once, 128 MiB in all. Times are measured, as the mean per call in a profiled training step (job 352 for torch compiled, job 389 for fused)."
%}

Averaged over two seeds, the step went from 307.32 ms to 304.44 ms (jobs 387
and 388), and the projected run time dropped 0.94%. The saving is small because
the tensor that no longer touches memory, $$y$$, is 512 wide, under a third of
the MLP's 1,792.

## A different trick, merging matrix multiplies

This last change is not epilogue fusion. Nothing is added after the loop.
Instead, three matrix multiplies become one, and the saving comes from inside
the K loop. It belongs in this post because it also keeps intermediate results
in registers.

The query, key and value projections of attention all multiply the same
normalized input by a 512 × 512 weight. Placing the three weights side by side
in one 512 × 1,536 matrix turns them into one matrix multiply. Most of the gain
came in the backward pass, where the gradient with respect to the input is a sum
of three products,

$$
\mathrm{d}x = \mathrm{d}q\, W_q^{\top} + \mathrm{d}k\, W_k^{\top} + \mathrm{d}v\, W_v^{\top}.
$$

As separate kernels, each product is written to memory, and all three are read
back to be added. With the merged weight this is a single matrix multiply with
$$K = 1{,}536$$. The loop runs over the query part, then the key part, then the
value part, and adds everything into the same running sum. Only the finished
$$\mathrm{d}x$$ is written.

Figure 10 shows the kernels before and after. The six backward multiplies took
3.91 ms per layer and the two merged ones take 2.81 ms. The normalization
backward that receives $$\mathrm{d}x$$ also gets faster, because it reads one
gradient and no longer has to add three. One kernel gets slower. The merged
multiply needs $$\mathrm{d}q$$, $$\mathrm{d}k$$ and $$\mathrm{d}v$$ side by side in
one buffer, so the rotary backward now also copies $$\mathrm{d}v$$ into it.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-qkv-kernels.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=10
    alt="Kernels for one layer's query, key and value backward on a shared time axis, read from bottom to top. With three weights, the RoPE and norm backward takes 2.02 ms, then each of q, k and v has a weight gradient multiply of 0.67 ms and an input gradient multiply of 0.63 ms, then one kernel adds the three parts and runs the RMSNorm backward in 2.73 ms, 8.66 ms in total. Merged, the RoPE and norm backward plus a copy of dv takes 2.56 ms, one weight gradient multiply 1.22 ms, one input gradient multiply 1.60 ms and the RMSNorm backward 2.12 ms, 7.50 ms in total."
    caption="The backward kernels around the query, key and value projections in one layer, read like Figure 7. RoPE is the rotary embedding, dW is the gradient of a weight and dx is the gradient of the projections' input. The dW outputs and the tensors saved in the forward pass are left out, and the order of the multiplies is schematic. Times are measured, as the mean per call in a profiled training step (job 145 for three weights, job 149 for merged). They are from the first version of the merge, before it was cleaned up for the trainer."
%}

In the version the trainer uses, the step got 10.3 ms faster, averaged over two
pairs of runs (job 163), and the projected run time dropped 2.7%.

## The three changes side by side

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p3-three-fusions.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=11
    alt="Horizontal bar chart of step time saved. SiLU gate in the MLP 41.1 ms, with a dashed line at 33 ms labelled calculated from bytes. Residual add and RMSNorm 2.9 ms. Merged query, key and value (K loop) 10.3 ms. Dots on the bar ends mark individual paired runs."
    caption="Measured step time saved by each change in this post, from timing the trainer with and without it in the same job. Bars are means and dots are the individual pairs, one pair for the gate (job 155), one per seed for the residual add and RMSNorm (jobs 387 and 388) and two for the merged projection (job 163). They were measured at different points in the project, when a step took about 458, 307 and 410 ms. The first two are epilogue fusions and the third is not. The dashed line is the calculated 33 ms from counting the gate's bytes."
%}

The gate fusion saved about four times as much step time as the next one.

The two epilogue fusions follow one rule. Whenever a matrix multiply's output
goes straight into elementwise work, or into a reduction over rows the tile
already holds, that work can happen in registers and the intermediate never
touches memory. Merging the projections applies the same thinking to a sum of
matrix multiplies. In training, the gated MLP still had to store $$g$$ and
$$u$$ for the backward pass, and Part 4 looks at recomputing them instead.

{% include spark-kernels-next.liquid %}
