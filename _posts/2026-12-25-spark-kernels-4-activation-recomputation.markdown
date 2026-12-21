---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 4: Activation Recomputation"
published: false
short_title: "Activation Recomputation"
series: spark-kernels
part: 4
layout: distill
tags: [machine-learning]
cover: hooker_valley_overlook.webp
cover_preview: hooker_valley_overlook_preview.webp
caption: Hooker Valley, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "Why the MLP stopped saving its gate and up pre-activations for the backward pass, and recomputed them instead, trading cheap FLOPs for expensive bytes."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

The forward pass of the MLP used to write two large tensors to memory only
because the backward pass reads them again later. I
stopped writing them and had the backward kernel recompute them from the
MLP's input instead. That costs extra matrix multiplies, but by Part 1's
roofline FLOPs are the cheap side on the Spark and bytes are the expensive
one. The training step got 13.0 ms faster (job 171), peak memory fell by
3.5 GiB, and the backward kernel, now doing three times the arithmetic, took almost
exactly as long as before.

Recomputing activations, often called gradient checkpointing, is usually a
way to save memory at some cost in time. Here it saved both.

{% include spark-kernels-series.liquid %}

## What the backward pass needs

Each of the 8 layers has a gated MLP. Write $$x$$ for its input, a
65,536 × 512 bf16 matrix with one row per token. The MLP computes two
**pre-activations**, the gate $$g = x W_{\mathrm{gate}}$$ and the up projection
$$u = x W_{\mathrm{up}}$$, each 65,536 × 1,792 in bf16. It then gates them into
$$h = \mathrm{silu}(g) \odot u$$ and projects back down to the output
$$h W_{\mathrm{down}}$$. In Part 3, the fused kernel computed $$g$$ and $$u$$ tile by
tile and applied the gate in registers before writing $$h$$. But it still
wrote $$g$$ and $$u$$ out to memory as well, because the backward pass needed
them.

Here's why. Going backward through the gate, the gradient with respect to
$$g$$ is the incoming gradient $$\mathrm{d}h$$ times
$$u \odot \mathrm{silu}'(g)$$, and the gradient with respect to $$u$$ is
$$\mathrm{d}h \odot \mathrm{silu}(g)$$. Both need $$g$$ and $$u$$ themselves,
and the output $$h$$ can't stand in for them. Take one element with
$$g = 0$$, $$u = 6$$ and incoming gradient 1. The output is
$$\mathrm{silu}(0) \cdot 6 = 0$$, but the gradient with respect to $$g$$ is
$$\mathrm{silu}'(0) \cdot 6 = 0.5 \times 6 = 3$$. Any other $$u$$ also gives
an output of 0, with a different gradient. So the forward pass saved four
tensors per layer, namely $$x$$ for the weight gradients, $$h$$ for the down
projection's weight gradient, and $$g$$ and $$u$$ for the gate.

The pre-activations are the big ones. Each is
$$65{,}536 \times 1{,}792 \times 2$$ bytes, which is 224 MiB, so $$g$$ and
$$u$$ together are 448 MiB per layer and 3.5 GiB (3.76 GB) across 8 layers.
For comparison $$x$$ is 64 MiB and $$h$$ is 224 MiB. All of these pile up
through the forward pass and are freed layer by layer in the backward.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-saved-memory.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Step plot of the memory held by the MLP's saved tensors over one training step. Both curves climb one step per layer through the forward pass of layers 1 to 8 and fall one step per layer through the backward pass. The grey curve, which stores the pre-activations, peaks at 5.75 GiB after layer 8. The green curve, which recomputes them, peaks at 2.25 GiB. The gap at the peak is 3.5 GiB."
    caption="Memory held by the MLP's saved tensors over one training step, calculated from the tensor shapes. Each layer's forward (layers 1 to 8) adds its saved tensors and its backward (layers 8 to 1) frees them. Storing the gate and up pre-activations (grey) costs 736 MiB per layer and peaks at 5.75 GiB. Recomputing them (green) leaves 288 MiB per layer for the input and h, and peaks at 2.25 GiB. The rest of the model's saved activations are left out."
%}

## Storing versus recomputing

Recomputing means the backward kernel loads the saved $$x$$ and the two
weight matrices, and redoes the two 65,536 × 512 × 1,792 matrix multiplies
to get $$g$$ and $$u$$ back. It does this tile by tile, so the recomputed
values live in registers and never touch memory. Per layer, this removes a
448 MiB write in the forward and a 448 MiB read in the backward, about
940 MB of traffic. In exchange it adds
$$2 \times 2 \cdot 65{,}536 \cdot 512 \cdot 1{,}792 = 240.5$$ GFLOPs.

Part 1's roofline says which side of that trade is cheaper. A kernel can't
run faster than its bytes divided by 228 GB/s, or its FLOPs divided by
95.5 TFLOPS, whichever is larger. I'll call that the kernel's **roofline
floor**.

Applied to the backward kernel, the floor makes a clear prediction. That
kernel computes $$\mathrm{d}h$$ with one matrix multiply and applies the gate's
derivative. It originally read the incoming gradient (64 MiB), the down
weights, and the stored $$g$$ and $$u$$ (448 MiB), and wrote the gradients
of $$g$$ and $$u$$ (448 MiB). That is 120 GFLOPs over about 1.0 GB per call,
an arithmetic intensity of 119 FLOPs per byte, well below the ridge at 419,
so memory sets its floor at 4.4 ms. The recomputing version reads $$x$$ and
the gate and up weights in place of the stored $$g$$ and $$u$$. It does
361 GFLOPs over about 0.61 GB, an intensity of 592, which puts it on the
compute side of the ridge with a floor of 3.8 ms. So by the roofline, tripling the arithmetic shouldn't make this kernel any
slower. The forward kernel just stops writing, and its floor drops from 3.4
to 2.5 ms per call. These floors are my calculation, counting each tensor
read or written once. Figure 2 puts both kernels on Part 1's roofline, before
and after.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-roofline.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Zoomed roofline on log axes, arithmetic intensity from 40 to 3,000 FLOPs per byte against throughput from 8 to 150 TFLOPS. Grey dots for the kernels that store the pre-activations sit on the memory roof, the backward at 119 FLOPs per byte and the forward at 310, both left of the ridge at 419. Arrows lead to green dots for the recomputing versions on the compute roof at 95.5 TFLOPS, the backward at 592 and the forward at 787."
    caption="The MLP's forward and backward kernels on the roofline, calculated from each kernel's FLOPs and the bytes it reads and writes once per call. The number by each dot is its arithmetic intensity, and each dot sits at the highest throughput the roofline allows there. Storing the pre-activations (grey) leaves both kernels left of the ridge, where memory sets the floor. Recomputing them (green) moves both onto the compute roof. Both axes are logarithmic and zoomed in from Part 1's roofline."
%}

Before the run, I recorded a prediction of 2 to 18 ms per step saved, 8 ms
expected, and about 3.8 GB less peak memory. The compiled evaluation pass
from Part 1 has no backward, so it already ran the forward kernel without
the write, at 2.84 ms per call against 4.59 ms with it in training (job 164).
Had that been above 3.3 ms, I wouldn't have gone ahead.

## The result

Job 171 timed 200 steps after 20 warmup steps, alternating the version that
stores the pre-activations and the version that recomputes them, twice. The
step went from 401.8 to 388.9 ms and from 402.3 to 389.3 ms, saving 12.96 and
13.01 ms. Peak allocated memory fell from 13.41 to 9.91 GiB, a drop of
3.50 GiB, matching the 3.5 GiB of pre-activations calculated above.
The projected run time (9,375 steps plus 100 evaluations, as in Part 1) fell
3.1%, from 65.8 to 63.8 minutes.

Figures 3 and 4 show the two kernels before and after, for one layer.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-gate-forward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="The MLP's fused forward kernel on a shared time axis, read from bottom to top. Storing, it computes the gate and up multiplies, the SiLU and the product and writes g, h and u in 4.58 ms, moving 736 MiB. Recomputing, it does the same operations, writes only h and takes 2.82 ms, moving 288 MiB."
    caption="One layer's fused forward kernel when it stores the pre-activations g and u and when it leaves them for the backward pass to recompute, read from bottom to top. Each grey panel is one kernel and its height is the GPU time it took. The lines marked saved are the tensors that recomputing no longer has to store. The MiB in each heading is everything the kernel read and wrote, calculated from the tensor sizes without the weights. The dimensions at the bottom are tokens × width. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. The boxes inside a panel aren't drawn to time. Times are measured, as the mean per call in a profiled training step (job 171)."
%}

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-gate-backward.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="The MLP's fused backward kernel on a shared time axis, read from bottom to top. Storing, it reads g, u and dy, multiplies dy by the transposed down weight and computes dg and du in 4.66 ms, moving 960 MiB. Recomputing, it reads only x and dy, computes g and u with two more matrix multiplies and takes 4.72 ms, moving 576 MiB."
    caption="One layer's fused backward kernel, read like Figure 3. The recomputing kernel reads x, which is 64 MiB, where the storing one reads g and u, which are 224 MiB each. It does three matrix multiplies where the other does one. Times are measured, as the mean per call in a profiled training step (job 171)."
%}

Figure 5 adds up all 8 layers and compares each kernel with its roofline floor.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-kernel-times.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Paired bar chart of kernel time per training step. Forward kernel, 36.6 ms when it stores the pre-activations and 22.5 ms when it doesn't. Backward kernel, 37.3 ms when it reads them and 37.8 ms when it recomputes them. Dashed marks show calculated roofline floors at 27.2, 20.1, 35.4 and 30.2 ms."
    caption="Time per training step of the MLP's forward and backward kernels, summed over the 8 layers. The bars are measured in a profiled step (job 171). The dashed marks are the roofline floors, calculated from each kernel's FLOPs and bytes at 95.5 TFLOPS and 228 GB/s. The forward kernel got 14.1 ms faster, and the backward kernel, with three times the arithmetic, only 0.44 ms slower."
%}

The forward kernel fell from 36.6 to 22.5 ms per step, or 2.82 ms per call.
Its two matrix multiplies are the same 240.5 GFLOPs as above, so it ran at
about 85 TFLOPS, close to the compute roof. The backward kernel went from
37.3 to 37.8 ms per step.

That flat backward didn't come for free, though. A Triton kernel runs as many
**programs**, each computing one tile of the output. The backward kernel now
works with three float32 tiles in one program, for the gate, the up
projection and $$\mathrm{d}h$$, and with its old launch configuration it got
slower. A **launch configuration** sets the output tile each program computes
(BM rows by BN columns), how much of the 512-long inner dimension it loads
per loop step (BK), how many warps (groups of 32 threads) run the program,
and how many of those loads it keeps in flight ahead of the arithmetic
(stages). Timed alone, the
recomputing kernel took 5.76 ms per call with the old configuration, against
5.06 ms for the version that read the stored values (job 169). Of the 21
configurations timed for the recomputing kernel, most were slower than reading
the stored values, and a few tied with it (Figure 6). The fastest was the forward kernel's own
configuration, at 4.81 ms.
These isolated times were only used to pick a configuration. In the
profiled training step the two versions ended up within 0.06 ms per call of
each other. So the roofline said
recomputing need not slow this kernel down, and the retuned configuration is
what made that hold in practice.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p4-launch-configs.svg"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="Dot plot with one row per launch configuration of the recomputing backward kernel, 21 rows sorted by time per call. A grey band at about 5.0 ms marks the kernel that reads the stored pre-activations. Only the top row, the forward kernel's configuration at 4.72 to 4.83 ms, sits clearly left of the band. The old configuration sits at 5.61 to 5.82 ms. The slowest two run off the axis at 14.8 and 20.8 ms."
    caption="Isolated time per call of the recomputing backward kernel at the training shape, one row per launch configuration, measured with triton.testing.do_bench in jobs 169 and 170. Configurations timed more than once have one dot per timing, and rows are sorted by their mean. The grey band spans the two timings of the backward kernel that reads the stored pre-activations with the old configuration, 5.00 and 5.06 ms. Four configurations land inside the band, so they tie with reading the stored values. The two slowest run off the right edge, with their times written there."
%}

The recomputing backward still sits further above its floor (37.8 against
30.2 ms per step) than the old one did (37.3 against 35.4). I only have kernel
times, not hardware counters, so I can't say whether it really became
compute-bound or what holds it above the floor. [TK: the repo doesn't say why
three float32 tiles made the old configuration slower, or why the recomputing
backward runs 7.5 ms per step above its roofline floor, and it doesn't measure
the kernel's DRAM traffic. An Nsight Compute run on `_gated_bwd_kernel` would
settle it.]

## Recomputing the same bits

One detail I liked. A matrix multiply sums 512 products for each output
element, and floating-point addition isn't associative, so summing in a
different order can give a slightly different bf16 value. The backward
kernel recomputes $$g$$ and $$u$$ through the same tile loop as the forward,
loading the 512-long inner dimension in the same blocks of 32, so each
element is summed in the same order. The recomputed values equal what the forward kernel used to store bit for
bit, at this model's shape and at three smaller ones, and with the model run
uncompiled the MLP's output, $$h$$ and all four gradients match too. Compiled
training isn't bitwise reproducible in this setup anyway, and there the MLP
weight gradients differed from the uncompiled ones by the same amount as
before the change (at most 0.0068 in the repo's gradient comparison).

The general rule I took from this is to look for saved tensors that are big,
cheap to rebuild from something already saved, and read by a kernel on the
memory side of the ridge. Here $$h$$ stayed saved, since the down
projection's weight gradient reads it. The next post applies the same thinking
to the loss and attention, where online softmax avoids writing their largest
matrices at all.

{% include spark-kernels-next.liquid %}
