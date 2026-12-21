---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 1: Profiling and the Roofline Model"
published: false
short_title: "Profiling and the Roofline Model"
series: spark-kernels
part: 1
layout: distill
tags: [machine-learning]
cover: mueller_lake.webp
cover_preview: mueller_lake_preview.webp
caption: Mueller Lake, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "Where the time goes in one training step of a small transformer on the DGX Spark, and the roofline model that explains why the matrix multiplies are not the problem."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

I recently spent some time making a small transformer train faster on an
NVIDIA DGX Spark. A full training run went from 83m 59s to 47m 00s, which is
44% less time, with the same model and data, and a final loss within the
spread of two runs of the original trainer.
Almost all of that came from writing GPU kernels by hand.

This series goes through the ideas behind those kernels, one per post. I want
each post to be short and to leave you with one picture in your head. None of
the ideas are new. They're the standard tricks of kernel writing, and seeing
them pay off on a real model is a good way to learn them.

{% include spark-kernels-series.liquid %}

This first post is about measuring. Before writing any kernel, we want to know
where the time goes and how fast each part could possibly be. The roofline
model answers the second question, and it ends up shaping everything that
follows.

## The setup

The model is a small Llama-style transformer with 8 layers, a hidden size of
512, 8 attention heads of size 64, an MLP width of 1,792 and a vocabulary of
4,096 tokens. Each training step processes 64 sequences of 1,024 tokens, so
65,536 tokens per step. A full run is 9,375 steps plus 100 evaluations. The
trainer uses bf16 autocast and `torch.compile`, so the starting point is
already PyTorch's compiled code, not eager mode.

The DGX Spark has an NVIDIA GB10 chip, where the CPU and GPU share one pool of
LPDDR5x memory. That memory is much slower than the HBM on a datacenter
GPU, and this matters a lot below.

## Where the time goes

The first thing to do is profile one training step. I ran PyTorch's profiler
over three steps of the compiled trainer and grouped the GPU kernels by what
they compute. One step took 501 ms of GPU time.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/step-breakdown.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Horizontal bar chart of GPU time per training step. Matrix multiplies take 196 ms. The other bars are residual add and RMSNorm 72 ms, attention 63 ms, SiLU gate 62 ms, rotary embedding 31 ms, query/key norm backward 22 ms, loss 21 ms, gradient cast 12 ms, query/key norm forward 11 ms, optimizer 6 ms and everything else 4 ms."
    caption="GPU time in one training step of the original compiled trainer, grouped by what each kernel computes (PyTorch 2.14.1). The orange bars are elementwise and row-reduction kernels, which do very little arithmetic per byte."
%}

The matrix multiplies are where most of the arithmetic happens, and they
take 196 ms, or 39% of the step. Attention takes another 63 ms. The remaining
240 ms or so goes to kernels like the RMSNorm, the SiLU gate of the MLP and
the rotary embedding. Each of these does a handful of operations per number,
and together they take more time than all the matrix multiplies.

That's surprising if you think of a GPU as a machine for doing arithmetic. To
see why it happens, we have to look at what the chip is good at.

## What the chip can do on paper

The GB10's GPU has two kinds of arithmetic unit. Its 6,144 **CUDA cores** are
general purpose, and they run things like adds, square roots and the SiLU. Its
48 **tensor cores** only multiply small matrices, and they do it in
low-precision formats like bf16. Figure 2 shows how fast each one could go if
it never waited for data, in TFLOPS (trillion floating point operations per
second).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p1-paper-arithmetic.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Dot plot of peak throughput on a log axis. Tensor cores reach 500 TFLOPS in fp4 and about 250 in fp8, bf16 and fp16. CUDA cores reach 31 TFLOPS in bf16, fp16 and fp32, and 0.48 in fp64. A tick on the bf16 tensor core row marks 95.5 TFLOPS, the fastest matrix multiply measured."
    caption="Peak arithmetic of the GB10's GPU by unit and number format. Filled dots come from NVIDIA's numbers. That is 31 TFLOPS in fp32 and 1,000 in sparse fp4 (<a href='https://www.hc2025.hotchips.org/assets/program/conference/day2/21_nvidia_skende_final.pdf'>Hot Chips slides</a>), with the other filled dots following from the ratios in the <a href='https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf'>Blackwell whitepaper</a>, where dense is half of sparse, bf16 and fp16 match fp32 and fp64 is 1/64 of it. NVIDIA doesn't publish the white ones. I estimated them as half of fp4, the ratio in <a href='https://forums.developer.nvidia.com/t/351993'>a benchmark on the NVIDIA forum</a>. The black tick is my own fastest matrix multiply."
%}

In bf16, the tensor cores can do about 8 times as much arithmetic as the CUDA
cores. All of that has to be fed with data, though, and the data starts out in
main memory. On its way to the cores it passes through the L2 cache, which the
whole GPU shares, then the L1 cache, and finally the registers, where the
arithmetic happens.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p1-paper-memory.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Dot plot of bandwidth on a log axis. Registers move about 248 TB/s, L1 and shared memory about 10.8 TB/s, the L2 cache 2.0 TB/s and main memory 273 GB/s."
    caption="Size and bandwidth of each level of the GPU's memory, added up over the whole GPU. NVIDIA publishes the sizes and <a href='https://docs.nvidia.com/dgx/dgx-spark/hardware.html'>the 273 GB/s of main memory</a> (filled), but no bandwidth for the other levels (white). The L1 and L2 dots are read speeds <a href='https://chipsandcheese.com/p/analyzing-nvidia-gb10s-gpu'>measured by Chips and Cheese</a>, with L1 read off their chart. The registers' dot is calculated. At 31 TFLOPS the cores do 15.5 trillion multiply-adds per second, and each one reads three 4-byte numbers and writes one."
%}

L2 is about 7 times as fast as main memory, and the registers are about 900
times as fast. A number that's already in a register is almost free to use
again, while going back to main memory for it is very slow. Most of this
series is about keeping numbers in registers for longer.

## Two numbers for the machine

A kernel reads its inputs from memory, does some arithmetic and writes its
outputs back. So two things limit how fast it can run, which are how fast the
chip can do arithmetic and how fast it can move bytes to and from memory. Real
kernels don't reach the numbers on paper, so I measured both on the Spark.

- The fastest matrix multiply I measured was 8192 × 8192 times 8192 × 8192 in
  bf16, at **95.5 TFLOPS**.
- Copying a large tensor, or computing `a + b` on large tensors, moved
  **228 GB/s** counting bytes read plus bytes written.

The ratio of the two tells us how much arithmetic a kernel has to do per byte
to keep the chip busy,

$$
\frac{95.5 \times 10^{12} \text{ FLOP/s}}{228 \times 10^{9} \text{ byte/s}} \approx 419 \text{ FLOPs per byte}.
$$

The number of FLOPs a kernel does per byte it moves is called its
**arithmetic intensity**. A kernel below about 419 FLOPs per byte finishes its
arithmetic before its data arrives, so it spends its time waiting on memory.
We call it memory-bound. A kernel above 419 is compute-bound.

Two examples make this concrete.

**Adding two tensors.** For `c = a + b` in bf16, each element needs two
2-byte reads and one 2-byte write, so 6 bytes, for 1 FLOP. The intensity is
$$1/6$$. At 228 GB/s that is $$228 \times 10^9 / 6 = 38$$ GFLOP/s, about
2,500 times below what the chip can do on a matrix multiply.

**A matrix multiply from training.** Multiplying the 65,536 × 512 activations
by a 512 × 512 weight matrix does $$2 \cdot 65536 \cdot 512 \cdot 512 = 34.4$$
GFLOPs. It reads the 64 MiB activation matrix and the 0.5 MiB weight, and
writes a 64 MiB output, so it moves 134.7 MB at the least. The intensity is
$$34.4 \times 10^9 / 134.7 \times 10^6 \approx 255$$ FLOPs per byte, which is
below 419, so even this matrix multiply is limited by memory. Its best
possible speed is $$228 \text{ GB/s} \times 255 \approx 58$$ TFLOPS, and it
measured 52.9.

## The roofline

Putting these on one plot gives the roofline model. The x-axis is arithmetic
intensity and the y-axis is throughput, both on a log scale. A kernel can't
go faster than either the memory bandwidth times its intensity (the sloped
line) or the fastest arithmetic I measured (the flat line). The two lines meet at the
ridge, 419 FLOPs per byte.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/roofline.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="Log-log roofline plot. A sloped memory roof at 228 GB/s meets a flat compute roof at 95.5 TFLOPS at about 419 FLOPs per byte. Four training-shape matrix multiplies sit just below the corner at 53 to 84 TFLOPS. The 8192 cubed matrix multiply sits on the flat roof. The point for a + b sits at the far lower left, at 0.04 TFLOPS."
    caption="The roofline of the DGX Spark. The blue dots are matrix multiplies measured on the shapes this model uses, plus the 8192³ multiply that sets the compute roof. The a + b point is calculated from the measured 228 GB/s and its intensity of 1/6."
%}

The training-shape matrix multiplies all sit near the corner, between 53 and
84 TFLOPS. There's a little room left above them, but not much. The
elementwise kernels are the opposite. They sit far down the sloped line with
`a + b`, so the only thing that matters for them is how many bytes they move.

The profile confirms this. Every compiler-generated elementwise or reduction
kernel that took more than 1 ms per step ran at 176 to 267 GB/s, which is the
same rate as a plain copy. For example, the forward SiLU gate took 23.4 ms per
step over its 8 calls and ran at 241 GB/s. These kernels are already as fast
as a copy, and a much faster version of any of them has to move fewer bytes.

## How close each operation is to its limit

The same reasoning gives every operation in the step a theoretical minimum
time. NVIDIA quotes 273 GB/s for the Spark's memory, so an operation that
moves $$B$$ bytes needs at least $$B / 273 \text{ GB/s}$$. The SiLU gate, for
example, moves 15.0 GB per step over the 8 layers, forward and backward. That
takes at least 55.1 ms, and it measured 62.4 ms, so 88% of its time was
unavoidable for a kernel that moves those bytes.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p1-limits.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Horizontal bars of measured GPU time per step, with the theoretical minimum as the coloured part of each bar. The minimum is 69% of the measured time for matrix multiplies, 82% for residual add and RMSNorm, 37% for attention, 88% for the SiLU gate, 85% for the rotary embedding, 78% for the query/key norm backward, 85% for the loss, 91% for the gradient cast and 91% for the query/key norm forward."
    caption="Theoretical against measured time for each operation. The whole bar is the measured time from Figure 1. The coloured part is the calculated minimum, the bytes the operation moves divided by 273 GB/s, and the percentage is the minimum as a share of the measured time. The optimizer is left out because I didn't record its bytes."
%}

The orange operations are at 78 to 91% of their limit, so there's little to
gain from running the same kernels faster. The matrix multiplies are at 69%.
Attention is the outlier at 37%, and Part 5 comes back to it.

Table 1 has the numbers behind the figure, along with how much arithmetic each
operation does. The SiLU gate's 15 billion FLOPs would take about 0.5 ms on
the CUDA cores at 31 TFLOPS. That is about a hundredth of the time its bytes
need. For the matrix multiplies the two are close. At the 95.5 TFLOPS
I measured, their arithmetic would take 134 ms, the same as their bytes.

<p class="table-caption"><b>Table 1.</b> Arithmetic, memory traffic and time per training step. Only the last column is measured. The FLOPs of the orange operations in Figure 5 are approximate hand counts, with each add, multiply, divide, exponential and square root as one. Bytes come from the sizes of the tensors each kernel reads and writes. For attention they are the least it could move, which is its inputs and outputs once each.</p>
<table class="data-table">
  <thead>
    <tr><th>Operation</th><th>FLOPs<br>(billions)</th><th>Memory<br>moved (GB)</th><th>Minimum<br>(ms)</th><th>Measured<br>(ms)</th></tr>
  </thead>
  <tbody>
    <tr><td>Matrix multiplies</td><td>12,782</td><td>36.6</td><td>134.2</td><td>195.9</td></tr>
    <tr><td>Residual add and RMSNorm</td><td>8.6</td><td>16.1</td><td>59.1</td><td>71.7</td></tr>
    <tr><td>Attention</td><td>1,924</td><td>6.4</td><td>23.6</td><td>63.2</td></tr>
    <tr><td>SiLU gate</td><td>15.0</td><td>15.0</td><td>55.1</td><td>62.4</td></tr>
    <tr><td>Rotary embedding</td><td>4.3</td><td>7.2</td><td>26.2</td><td>30.7</td></tr>
    <tr><td>Query/key norm backward</td><td>3.8</td><td>4.7</td><td>17.3</td><td>22.2</td></tr>
    <tr><td>Loss</td><td>2.7</td><td>4.8</td><td>17.7</td><td>20.9</td></tr>
    <tr><td>Gradient cast to bf16</td><td>0</td><td>3.0</td><td>11.1</td><td>12.2</td></tr>
    <tr><td>Query/key norm forward</td><td>0.9</td><td>2.8</td><td>10.4</td><td>11.4</td></tr>
  </tbody>
</table>

These minimums assume an operation has to move the bytes it moves now. The way
past them is to move fewer, and that is the theme of the rest of the series.
Almost every kernel we'll look at is a way to avoid writing a tensor to memory
and reading it back.

## Two free wins first

Before writing any kernels, two changes sped things up without touching the
model. I'll measure them by projected run time, which is 9,375 times the step
time plus 100 times the evaluation time.

**Upgrading PyTorch.** Moving from PyTorch 2.9.1 to 2.14.1 made every matrix
multiply I measured faster, as Figure 6 shows. The 8192³ one went from 62.9 to
95.5 TFLOPS, and the training-shape ones gained between 3.3 and 20.3 TFLOPS
each. The step time went from 578.3 to 500.1 ms, and the projected run from
101.8 to 89.6 minutes, 12% less.

The speedup comes from cuBLAS, NVIDIA's matrix multiply library, which each
PyTorch release ships its own copy of. I checked by swapping the copies. PyTorch
2.9.1 with the newer cuBLAS reached 96.3 TFLOPS on the 8192³ multiply, and
2.14.1 with the older one fell back to 62.7 (job 1435). NVIDIA's
[release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html)
for CUDA 13.0 Update 2, whose cuBLAS falls between the two I swapped, list
improved bf16 matrix multiply performance on the DGX Spark.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p1-upgrade.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="Paired dot plot of bf16 matrix multiply throughput on PyTorch 2.9.1 and 2.14.1. The 8192 cubed multiply goes from 62.9 to 95.5 TFLOPS, a gain of 32.6. The four training shapes gain 3.3 (attention projection), 14.2 (MLP up), 20.3 (MLP down) and 9.2 (output head) TFLOPS."
    caption="Throughput of plain bf16 matrix multiplies on PyTorch 2.9.1 (grey) and 2.14.1 (green). Each dot is measured, the median of 10 runs in pasar job 66. The number beside each pair is the gain in TFLOPS, calculated from the two dots. Each training shape multiplies the 65,536 × 512 or 65,536 × 1,792 activations by one weight matrix, 512 × 512 for the attention projection, 512 × 1,792 for MLP up, 1,792 × 512 for MLP down and 512 × 4,096 for the output head."
%}

**Compiling evaluation.** The trainer compiled the training step but ran
evaluation eagerly. Compiling the evaluation forward pass took each evaluation
from 6.88 to 2.70 seconds, and cut the projected run by another 7.8%, to
82.6 minutes. Figure 7 shows what each change took off a full run.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p1-projected.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=7
    alt="Stacked horizontal bars of projected run time in minutes. PyTorch 2.9.1 takes 90.4 for training steps plus 11.5 for evaluations, 101.8 in total. PyTorch 2.14.1 takes 78.1 plus 11.4, 89.6 in total. PyTorch 2.14.1 with compiled evaluation takes 78.1 plus 4.5, 82.6 in total."
    caption="Projected time for a full run, calculated from the measured time per training step and per evaluation. The PyTorch upgrade shortens the training steps and leaves evaluation almost unchanged. Compiling evaluation cuts its share from 11.4 to 4.5 minutes."
%}

With both in place a full run took 83m 59s, and that's the baseline for the
rest of the series. All the later wins come from kernels.

## What comes next

The next posts each take one idea that moves fewer bytes.

- **Kernel fusion** combines several elementwise operations into one kernel,
  so intermediate results stay on the chip.
- **Epilogue fusion** applies elementwise work, like the SiLU gate, to a
  matrix multiply's output before it is written to memory.
- **Activation recomputation** recomputes some tensors in the backward pass
  instead of storing them, trading cheap FLOPs for expensive bytes.
- **Online softmax** computes the loss and attention without ever writing
  their largest matrices.
- **Persistent kernels, TMA and overlap** cover the long tail of smaller
  scheduling changes.
- **Verifying numerical correctness** covers how to check that a faster kernel
  still trains the same model.

Together these took the step time from 500 ms to 281 ms.

{% include spark-kernels-next.liquid %}
