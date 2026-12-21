---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 6: Persistent Kernels, TMA and Overlap"
published: false
short_title: "Persistent Kernels, TMA and Overlap"
series: spark-kernels
part: 6
layout: distill
tags: [machine-learning]
cover: sealy_tarns_trail.webp
cover_preview: sealy_tarns_trail_preview.webp
caption: Sealy Tarns Track, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "The long tail of small kernel changes after the big ideas, covering persistent kernels, TMA copies, overlapping work and packed tensors, and how to measure a win that is smaller than the noise between runs."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

After the big ideas of the last four posts, a training step took 335.89 ms
and a full run was projected at 55.13 minutes. The next 27 changes brought it
to 281.08 ms and 46.24 minutes, 16.1% less. Of those 27, 22 moved the
projection by less than 1% each, so the work was in finding many small wins
and telling them apart from noise.

{% include spark-kernels-series.liquid %}

This post covers the scheduling and data-movement changes, then how I
measured wins smaller than the 1.5% that the same code varied between jobs.

## The long tail

Figure 1 draws the kernel repo's table of changes as a staircase of the
projected run time from Part 1, which is 9,375 times the step time plus 100
times the evaluation time.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-waterfall.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Staircase of projected run time over 42 rows of changes. The top panel starts at zero and falls from 101.8 to 46.2 minutes, with large drops in the first 15 rows. The bottom panel zooms in on rows 16 to 42, which fall from 53.9 to 46.2 minutes in many small green steps, apart from two yellow rows."
    caption="Projected run time after each row of the README table in the kernel repo, coloured by the post that covers the change. Each step of the staircase is the projection after one row, so the drop from the step before is what that change saved. The projections are calculated from measured step and evaluation times. Rows 3b, 37 and 39 re-measure code that was already in place, so they are white, as is row 1, the starting point. The top panel starts at zero, and the bottom panel zooms in on rows 16 to 42."
%}

Rows 16 and 21 are epilogue fusions from Part 3 and saved 1.73 minutes. The
green rows saved 7.15 minutes, and I skip the few of them that are small
fusions.

Figure 2 ranks what each change in this post saved per step in paired
trials, which the last section explains. The largest, grouping the MLP weight
gradients, saved 3.17 ms or 1.06% of a step. Every mean saving was smaller
than the 1.5% that the same code varied between two days.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-savings.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Horizontal bar chart of 14 changes ranked by the share of step time they saved. Bars run from 1.06% (3.17 ms) for grouped weight gradients down to 0.05% (0.14 ms) for the persistent kernel against four buffers. All bars stop well short of a dashed line at 1.5% for the same code on two days. Dots for single pairs scatter around each bar, and one of the two persistent-kernel pairs is below zero."
    caption="Step time saved by each change in this post, as a share of the control arm's mean step time, with the mean in milliseconds on the right. README rows are in brackets. Bars are means and dots are single paired trials, all measured. The percentages and means are calculated from the per-pair times in the kernel repo. Rows 24, 26, 27, 29, 30, 40 and 41 average four pairs, and the others two. Row 17 timed updates 21 to 50 (jobs 256 and 258), and the rest timed updates 21 to 200. Row 35's packed residuals are timings the repo labels diagnostic (jobs 793 and 794). Row 31 is compared against four buffers (jobs 680 and 681). The other jobs are 319 and 320 (TMA forward), 328 and 329 (TMA backward), 398 and 399 (row 22), 450, 451, 458 and 459 (row 24), 495, 496, 508 and 509 (row 26), 533, 534, 538 and 539 (row 27), 605, 606, 614 and 615 (row 29), 622, 623, 641 and 642 (row 30), 1033 to 1036 (row 40), 1091 and 1112 to 1114 (row 41), and 1122 and 1123 (row 42). The dashed line is the 1.5% difference between rows 3 and 3b."
%}

## Grouped and persistent kernels for the MLP weight gradients

The MLP backward pass computes three weight gradients per layer, for the gate,
up and down projections. Each is a matrix multiply that sums over all 65,536
tokens of the step. For the gate, the transposed 65,536 × 512 input times the
65,536 × 1,792 output gradient gives a 512 × 1,792 result. Across 8 layers
that was 24 separate multiplies, taking 36.55 ms per step in one profile (job
512).

Row 27 computed all three gradients of a layer in one kernel launch. The 8
launches took 33.50 ms (job 542), and the step got 3.17 ms faster. Figure 3
shows one layer before and after.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-weight-gradients.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Kernels for one layer's three MLP weight gradients on a shared time axis, read from bottom to top. Separate, the down gradient takes 1.55 ms, the gate gradient 1.51 ms and the up gradient 1.51 ms, 4.57 ms in total. Grouped, one kernel reads h, dy, dg, x and du and computes all three gradients in 4.19 ms."
    caption="The kernels for the weight gradients of one MLP, before and after grouping, read from bottom to top. Each grey panel is one kernel. Its height is the GPU time it took, and it starts where the last one ended, so the top of each stack is the total. A line that crosses a panel's edge goes through memory, and a line inside a panel stays in registers. The boxes inside a panel aren't drawn to time. dW is a weight gradient, h is the down projection's input, x is the input of the gate and up projections, and dy, dg and du are the gradients of the three projections' outputs. Grouped, x is read once instead of twice. The order of gate and up is schematic, and the casts of dW to float32 and the other kernels that run in between are left out. Times are measured, as the mean per call in a profiled training step (job 512 for separate, job 542 for grouped). The gate and up multiplies were profiled together, so each shows their shared mean."
%}

A kernel runs as many thread blocks, groups of
threads that each compute one tile, a rectangular piece of the output. Each
block of this kernel loads the next slices of
tokens into a ring of buffers in shared memory, the small on-chip memory a
block's threads share, while it multiplies the current slice. Row 30 added a
fourth buffer, using 90,144 bytes of shared memory per block instead of
67,608, and saved 1.15 ms more.

Row 31 made the kernel persistent. A normal kernel launches one thread block
per output tile, and the GPU starts each block on a streaming multiprocessor
(SM) when one is free. A persistent kernel launches a fixed set of blocks,
usually one per SM, and each block works through several tiles in turn. The
GB10 has 48 SMs, so this kernel launches 48 blocks. Cutting the 512 rows of
the gate and up gradients into 4 bands of 128 and the 1,792 columns into four
bands of 288 and two of 320 ($$4 \times 288 + 2 \times 320 = 1792$$) gives 24
tiles each, 48 together. The 1,792 × 512 down gradient, cut into eight row
bands of 160 and four of 128 by four column bands of 128, gives 12 × 4 = 48
more. So each block computes one gate or up tile, then one down tile in the
same shared memory.

It saved 1.76 ms per step against three buffers but nearly tied with four,
losing 0.73 ms with one random seed for the initial weights and winning
1.00 ms with the other (the bottom row of Figure 2). Row 31 cut the
projected run time by only 0.11%.

## TMA

Before multiplying a tile, a block copies it into shared memory. Usually the
block's threads do this, each computing addresses and loading a few elements.
The tensor memory accelerator (TMA) is a GPU copy unit that moves a whole tile
instead. The kernel describes the
tensor once, in a tensor descriptor holding its shape and strides. Then one
instruction asks the TMA to copy the tile at given coordinates into shared
memory and signal a barrier, a counter in shared memory that the block's threads
wait on, when the bytes arrive. The compiled MLP forward
kernel has nine of these `cp.async.bulk.tensor` instructions. Figure 4 compares
the two ways.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-tma.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=4
    alt="Schematic with two columns, read from bottom to top. On the left, four threads each copy part of a tile from a tensor in memory into the thread block's shared memory, where a multiply reads it. On the right, the threads send one request to the TMA, which copies the whole tile into shared memory and signals a barrier that the threads wait on."
    caption="Copying one tile into shared memory with threads (left) and with the TMA (right), read from bottom to top. The blue cells are the tile. On the right, the threads send one request, the TMA copies the whole tile, and the barrier tells the threads when the bytes have arrived. This is a schematic. A real block has more threads and larger tiles, and nothing here is timed."
%}

TMA loads saved 1.62 ms per step in the MLP forward pass, 2.65 ms in the
backward pass (both row 18) and 1.30 ms in the attention output projection
(row 22). The repo doesn't say which part of the copy got cheaper.

## Overlapping work

Overlap means running two independent pieces of work at once, so one hides
some of the other's time. The buffer ring above overlaps loads with the
multiply. In row 17, the CPU prepares the next batch and does its bookkeeping
while the GPU runs the AdamW update, which saved 1.33 ms per step on its own.

Rows 40 and 41 overlap two kernels. A CUDA stream is a queue of kernels that
run in order, and kernels on different streams can run at once. The forward
pass split a step's 64 sequences into four slices, and while the MLP gate ran
on one slice, the attention output projection for the next slice ran on a
second stream. Figure 5 shows this for one layer. The gate for a slice needs
that slice's projection to finish first, so the first projection and the last
gate run alone.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-overlap.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=5
    alt="Two pairs of kernel stacks on a time axis in milliseconds, read from bottom to top. In each pair, the attention projection runs slices 1 to 4 on the left while the MLP gate runs one slice behind on the right. With 16 sequences per slice, the gate waits about 0.08 ms after each of its first three slices and the last gate ends at 4.19 ms. With slices of 19, 17, 15 and 13 sequences, the waits almost disappear and the last gate ends at 4.04 ms."
    caption="The attention output projection and the MLP gate of one layer, read from bottom to top. Each grey panel is one kernel launch, and its height is the time it ran for. Panels side by side run at the same time. The arrow shows that a slice's gate needs its projection. Orange marks the time the gate's stream waits for the next slice's projection. Seqs is short for sequences. Times are measured, as means over six layers and two batches in a replay of these kernels outside training (job 1027). The down projection that follows is left out."
%}

With four even slices, each projection finished about 0.08 ms after the gate
beside it, and the next gate had to wait. Tapering the slices to 19, 17, 15
and 13 sequences pairs a larger gate slice with a smaller projection slice, so
the two finish almost together.

Row 40 added the overlap with even slices, along with the pinned input buffer
below, and saved 0.97 ms per step. Row 41 tapered the slices and added grouped
attention, which computes the next two sequences' query, key and value
projections alongside the current two sequences' attention. It saved 2.21 ms.

## Two smaller changes

**Alternating long and short tiles** (row 29). The attention backward cuts
each sequence of 1,024 tokens into 16 tiles of 64 tokens and gives each thread
block one tile. A query block takes one query tile and loops over the key tiles
it can see. With a causal mask, the first query tile sees one key tile and the
last sees all 16. A key block does the reverse, looping over the query tiles
that can see its key tile. So some blocks do 16 times as much work as others.
The GPU starts the blocks in a fixed order, and alternating means that the
order mixes long blocks with short ones.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-tiles.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=6
    alt="At the top, a triangle of the 16 by 16 pairs of query and key tiles that a causal mask allows. A query block does one row, so tile 13 has 13 pairs, and a key block does one column, so tile 13 has 4 pairs. Below, three bar charts show the pairs in each of 32 blocks in starting order. The first version falls steadily from 16 to 1. Row 23 swaps between long query blocks and short key blocks, then the reverse. Row 29 also swaps within each kind of block."
    caption="Top, the pairs of query and key tiles that a causal mask leaves for one head. Bottom, the 32 blocks for that head in the order the GPU starts them. The height of a bar is the number of tile pairs the block works through, from 1 to 16. The counts are calculated from the kernels' tile formulas and aren't timings."
%}

Figure 6 shows the three orders I used. The first version started the longest
blocks first. Row 23 paired each long query block with a short key block, so by
row 29 the order was already mixed. Row 29 mixed it further by making the query
blocks and the key blocks each swap between long and short.

Row 29 saved 0.88 ms per step over four pairs, about half of the 1.42 to
1.71 ms that isolated tests had predicted. It also changed how the kernel
rounds one term and how it is launched, and the repo doesn't separate those
effects from the order.

**One pinned buffer** (row 42). Each step also copies a batch of token IDs to the GPU through pinned memory,
CPU memory the GPU can copy from asynchronously. Row 42 allocated one pinned
buffer once and refilled it every step, instead of using a fresh one per
batch. That saved 0.68 ms per step, or
$$9375 \times 0.68 \text{ ms} \approx 6.4$$ seconds over a run.

## Packed tensors

In the repo, "packed" means storing the same values in fewer or better
arranged bytes, in three places.

**Packed down weights** (row 18). Each layer makes a contiguous transposed
copy of its 1,792 × 512 bf16 down weight, 1.75 MiB, before the forward
multiply. With that layout PyTorch picked a different matrix multiply kernel
(nvjet instead of CUTLASS), and the eight down projections went from 13.32 to
12.00 ms per step, including 0.24 ms for the copies (jobs 317 and 318).

**Packed skip gradients** (rows 24 and 26). The backward pass keeps the
residual stream's gradient, the skip gradient, in FP32 and also needs a bf16
copy, which is the rounded top 16 bits. So the producing kernel writes the
bf16 copy, the low 16 bits and one carry bit from the rounding, and the next
kernel rebuilds the exact FP32 value (Figure 7). The carry bit is needed
because rounding can change the top half. For example, 1.005859375 is
`3F80 C000` in hexadecimal. Its low half rounds the top half up to `3F81`, so
the carry bit is 1. The next kernel subtracts it to get `3F80` back, then
attaches `C000`.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-skip-bits.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=7
    alt="Strips of bits for one gradient value. Before, a 32-bit FP32 value (128 MiB for the tensor) and a separate 16-bit bf16 copy (64 MiB) are written, 192 MiB in total. Packed, the bf16 copy (64 MiB), the low 16 bits of the mantissa (64 MiB) and one carry bit (4 MiB) are written, 132 MiB in total."
    caption="The bits stored for each value of the skip gradient. Pink is the sign bit. Before, the top half was in effect written twice, once in the FP32 value and once rounded in the bf16 copy. Packed, the bf16 copy stands in for the top half. Sizes are calculated for 65,536 × 512 values."
%}

The first kernel writes 60 MiB less. The next one reads 132 MiB instead of
128, so a pair of normalization kernels moves 56 MiB less.

**Packed residuals** (row 35). The forward pass saves an FP32 residual of
65,536 × 512 values, 128 MiB, at each output and down projection. The packed
format keeps the sign and all 23 mantissa bits but stores the exponent as a
4-bit code relative to a per-row base, so most values take 28 bits. A value
whose exponent doesn't fit gets code 15 and reads its exponent from a separate
escape plane (Figure 8). On a real batch 0.0296% of values needed it (job 557).

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-residual-bits.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=8
    alt="Strips of bits for one residual value. FP32 has 1 sign bit, 8 exponent bits and 23 mantissa bits. Packed, a 4-bit code replaces the exponent, giving 28 bits, with a separate 8-bit exponent in an escape plane read only for code 15. Below, for a row whose RMS is 1, codes 0 to 14 stand for FP32 exponents 115 to 129, and the value 1.0 has exponent 127 and code 12."
    caption="The bits stored for each value of the residual. Pink is the sign bit. The bottom strip shows what the codes mean for a row whose root mean square (RMS) is 1. Codes 0 to 14 cover every magnitude from 2⁻¹² up to just under 8, and code 15 sends the reader to the escape plane."
%}

Saving 4
bits on each of $$65536 \times 512 = 33{,}554{,}432$$ values saves 16 MiB per
pass over a residual. Six of the eight layers pack both residuals, and each is
written once and read twice, so per step the packing saves at most

$$
12 \times 3 \times 16 \text{ MiB} = 576 \text{ MiB}.
$$

At the 228 GB/s memory bandwidth measured in Part 1, that is

$$
\frac{576 \times 2^{20} \text{ bytes}}{228 \times 10^{9} \text{ bytes/s}} \approx 2.65 \text{ ms}.
$$

That bound ignores the escape plane and the packing work. In training,
packing saved 1.20 ms per step (jobs 793 and 794), a timing the repo labels
diagnostic because row 35 bundles it with two other changes.

## Measuring a 0.2% win

Early in the project, the same code took 500.13 ms per step on one day and
507.76 ms on the next (rows 3 and 3b), a 1.5% swing. Every mean saving in
Figure 2 is smaller than that, so comparing a
new run against an old number would mostly measure which day it ran.

So each change ran as a paired trial. One job trained the current best
configuration (the control) and the same plus one change (the trial) back to
back, from the same weights on the same batches, timing updates 21 to 200. From row 23 on, most rows average
four pairs, with two model seeds each run in both orders. Figure 9 shows why
the order matters.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-paired.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=9
    alt="Dot plot of four paired jobs. In each, a grey dot for the control and a green dot for the trial. With the control first, the trial was 0.10 ms slower in job 1033 and 1.25 ms faster in job 1036. With the trial first, it was 1.13 ms faster in job 1035 and 1.60 ms faster in job 1034."
    caption="The four paired trials behind row 40, which adds projection and gate overlap plus pinned input reuse. Each row is one job that ran the control (grey) and the trial (green) back to back. All times are measured over updates 21 to 200. The control alone spans 1.99 ms across the four jobs, about twice the 0.97 ms mean saving."
%}

With the control first, the trial won by 0.57 ms on average, and with the
trial first it won by 1.36 ms. Whichever arm ran first tended to look faster.
Figure 10 shows the same pattern in all nine changes that I ran as four pairs,
and the repo doesn't say why. Running both orders gives that advantage to
each arm equally often, so it cancels in the mean of 0.97 ms. A single pair could have reported
anything from 0.10 ms slower to 1.60 ms faster.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p6-order.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=10
    alt="Dot plot of nine changes. For each, a white dot gives the mean saving of the two pairs where the control ran first and a black dot the two pairs where the trial ran first. The black dot is to the right in every row, from almost level for alternating tiles (0.86 against 0.90 ms) to about twice as far for grouped weight gradients (2.18 against 4.16 ms)."
    caption="Mean step time saved in the two pairs where the control ran first (white) and the two where the trial ran first (black), for every change in this post with four paired trials. Each mean covers one pair per model seed. The saving each row reports is the average of the two dots. The pair times are measured, and the means are calculated from them. README rows are in brackets. The pinned input row is its first test (jobs 953, 954, 980 and 981), before row 42 retested it. Row 31 is compared against three buffers here, and the other jobs are listed under Figure 2."
%}

Each pair also compared the two arms' losses and predictions, because a
faster kernel is only useful if it trains the same model. That check is the
subject of the last post.

{% include spark-kernels-next.liquid %}
