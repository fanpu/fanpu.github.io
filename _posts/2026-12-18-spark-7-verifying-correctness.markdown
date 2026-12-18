---
title: "Spark 7/7 · Verifying Correctness"
date: 2026-12-18 12:01:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "The original trainer took 83m 59s. The optimized trainer took 47m 00s. How close should their answers be?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 7 of 7*

## How close are two original runs?

- Repeat the original trainer with the same seed and batches. Compare its two validation curves before judging the optimized one. What counts as a meaningful gap?

## One gradient changed 58 weight tensors

- [Replay one update](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#why-the-packed-rotary-step-changed-58-parameter-tensors) from two optimized runs. Only the embedding gradient differed before clipping. The global gradient norm shifted from 17.570116 to 17.570114.
- Clipping scales every layer by the same multiplier. Force both runs to share it. Differences in 57 of the 58 tensors disappear.

## What did 47 minutes buy?

- Use [one evaluator on the same tokens](https://github.com/fanpu/spark-llm-kernels/blob/main/results/paired/hill42.md#time-and-quality). The optimized loss of **2.930698** landed between the originals at 2.930654 and 2.931339.
- Compare next-token agreement too. The optimized and original runs agreed 78.01% of the time. The two originals agreed 78.06%. What does one full seed leave open?

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · **Part 7**
