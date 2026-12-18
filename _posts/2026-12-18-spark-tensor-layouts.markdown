---
title: "Spark 5/7 · Moving Fewer Bytes Without Losing a Bit"
date: 2026-12-18 12:03:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "In one batch, over 99.9% of the residual values could travel in 28 bits instead of 32. The trick used more memory to move less data."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 5 of 7*

## Count the trips a tensor makes

- Follow the running sum passed between transformer layers, called the *residual*. A single array of 65,536 rows and 512 columns occupies 128 MiB at full precision.
- Mark one write and two reads. The six internal layers each save two such arrays, one after attention and one after the MLP. What would we save across those twelve arrays if we could skip four bits per value on every trip?

## Where can four bits hide?

- Split a 32-bit floating-point value into its sign, exponent and fraction. Which part tends to be similar across a row?
- Work through [the packing scheme](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/residual28.md). With a base exponent of 115, the raw exponent 127 becomes the four-bit code 12. Reserve code 15 for values that need their original exponent.
- Count the exceptions in a real batch. Only 0.0296% of values needed the extra lookup. Why reserve 192 MiB of extra space for such a rare event?

## How much time should that save?

- Account for the extra reads caused by exceptions. At 228 GB/s, within our [measured bandwidth range](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#roofline-pasar-job-66), skipping about 565 MiB per update would save 2.60 ms before the cost of packing and unpacking.
- Compare the estimate with [two training trials](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-packing-alone-with-the-embedding-scale-reduction-fixed-at-four-warps) that held the order of summation fixed. Packing saved 2.00 ms per update on average.

## How do we know the missing bits came back?

- Test unusual values such as negative zero. Then compare all 200 training losses and the final weight hashes within each pair.
- Contrast packing with [changing the layout of matrix weights](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#packed-down-weights-and-split-norm-backward). What does the next kernel need to read?

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · [2](/blog/2026/spark-cross-entropy/) · [3](/blog/2026/spark-mlp-recomputation/) · [4](/blog/2026/spark-fused-attention/) · **Part 5** · [6](/blog/2026/spark-scheduling/) · [7](/blog/2026/spark-numerical-agreement/)
