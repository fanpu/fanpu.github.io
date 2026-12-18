---
title: "Spark 4/7 · Optimizing the Output Layer"
date: 2026-12-18 12:04:00 +0800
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

*From 84 to 47 minutes on the DGX Spark · Outline 4 of 7*

## One target out of four

- Give one token four possible successors. Compute the loss from the correct token’s score and a summary of all four scores. Which numbers must survive until backward?

## A 512 MiB temporary

- Scale up to 64 sequences, 1,024 positions and 4,096 scores per position. At two bytes each, writing the scores once costs 512 MiB.
- Walk through [one-pass cross-entropy](https://github.com/fanpu/spark-llm-kernels/blob/main/results/onepass_ce.md#what-was-built). Keep the last position of each sequence to avoid a copy, give it zero gradient and average only over valid targets.

## Two slower multiplies, one faster step

- Our [output layer](https://github.com/fanpu/spark-llm-kernels/blob/main/results/head_loss.md) discards the scores during evaluation. During training it saves them, then reconstructs their gradients inside two matrix multiplications.
- Both multiplies took longer. Removing a separate pass still [saved 2.77 and 3.53 ms per step](https://github.com/fanpu/spark-llm-kernels/blob/main/results/head_bwd.md#timing-job-187). Where else might repeating work pay off?

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · **Part 4** · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
