---
title: "Spark 6/7 · Closing the Remaining Gap"
date: 2026-12-18 12:02:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "What helped after the big kernel changes, and why did we split a batch of 64 into groups of 19, 17, 15 and 13?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 6 of 7*

## What was left after the big fusions?

- Compare the [54m 30s and 47m 00s runs](https://github.com/fanpu/spark-llm-kernels/blob/main/results/paired/hill42.md#time-and-quality). Separate the full seven-and-a-half-minute gap from the gain of any one experiment.
- Trace [a specialized MLP and attention implementation](https://github.com/fanpu/spark-llm-kernels/blob/main/results/overnight/real.md) and [grouped weight gradients](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#group-the-three-mlp-weight-gradients). How do we find smaller opportunities in the remaining step time?

## When can the next chunk start?

- Split 64 sequences into four groups of 16. Once the attention projection finishes a group, the MLP gate can process it while the projection starts the next group.
- In one replay, the middle projection finished 103 microseconds after its paired gate. Which group would you shrink?

## Run the schedule in reverse

- Compare equal groups with 19, 17, 15, 13 and then 13, 15, 17, 19. [On the first batch](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/gate_taper.md), shrinking groups saved 0.141 ms per layer. Growing groups cost 0.176 ms.
- Check the second batch. Did closer finish times also mean less elapsed time?

## From one layer to the training step

- In [four training comparisons](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-grouped-attention-with-tapered-overlap-before-the-full-run), changing the split **and** grouping attention heads saved 2.21 ms per update on average. Which experiment isolates the split?
- All three schedules produced identical outputs in the layer test. What would it take to show that for a whole run?

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · **Part 6** · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
