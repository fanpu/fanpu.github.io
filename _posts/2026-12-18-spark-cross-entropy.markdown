---
title: "Spark 2/7 · How Much Memory Does a Loss Need?"
date: 2026-12-18 12:06:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Predicting the next token produces 512 MiB of scores per batch. Which of those scores do we need to keep?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 2 of 7*

## Four scores, one target

- Start with four possible next tokens. Compute the loss for the correct token using its score and a single number that summarizes all four scores.
- Scale up to 64 sequences of 1,024 positions and 4,096 vocabulary entries. At two bytes per score, the full tensor of scores, or *logits*, occupies 512 MiB. How many times do we read it?

## The last token has no target

- Follow a three-token sequence through the usual shift and slice. Why can dropping one position force a copy of almost the entire batch?
- [Keep the last row and give it zero gradient](https://github.com/fanpu/spark-llm-kernels/blob/main/results/onepass_ce.md#what-was-built). Average over valid targets only. Derive the backward pass in PyTorch, then compare [506.47 and 492.11 ms per step](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_onepass_ce.md#timing-in-the-model-job-129).

## Can the scores stay on the GPU core?

- Compute part of the loss while the [output projection](https://github.com/fanpu/spark-llm-kernels/blob/main/results/head_loss.md) still has the scores at hand. Evaluation can discard them. Our training kernel saves them for backward.
- Compute one gradient for the projection weights and another for the input. Each multiplication reconstructs the score gradient as it reads the logits. Which large write disappears?

## Two slower multiplies, one faster step

- Account for the removed pass and the extra arithmetic in the [kernel timings](https://github.com/fanpu/spark-llm-kernels/blob/main/results/head_bwd.md). Check the savings against the two training comparisons, 2.77 and 3.53 ms per step.
- Revisit the same gradient when [one kernel computes both gradients](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#compute-the-two-output-head-gradients-together). Which costs remain?

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · **Part 2** · [3](/blog/2026/spark-mlp-recomputation/) · [4](/blog/2026/spark-fused-attention/) · [5](/blog/2026/spark-tensor-layouts/) · [6](/blog/2026/spark-scheduling/) · [7](/blog/2026/spark-numerical-agreement/)
