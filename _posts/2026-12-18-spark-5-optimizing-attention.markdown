---
title: "Spark 5/7 · Optimizing Attention"
date: 2026-12-18 12:03:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Recomputing worked for the MLP. In attention, saving the transformed queries and keys was worth the extra write."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 5 of 7*

## Four tokens, one popular key

- Draw the ten allowed connections in four-token causal attention. The first key serves four queries. The last serves one. Count the repeated work in tiles of two queries by two keys.

## What should survive until backward?

- Follow [queries and keys](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_merged_qkv.md) through rotation and normalization. In the first design, several tiles repeated both transformations on the same inputs during backward.
- [Save the transformed values](https://github.com/fanpu/spark-llm-kernels/blob/main/results/attention_bwd.md#a-first-design-that-recomputed-q-and-k-in-the-backward-job-180) instead. Writing them cost about 0.39 ms per layer in the forward pass. How many times did backward reuse them?

## Measure the whole attention path

- Split the [profile](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_fused_attention.md) into forward and backward. Most of the gain came from backward.
- The complete change saved **31.4 ms per training step** across two comparisons. That includes the new attention kernels as well as the decision to save values.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · [3](/blog/2026/spark-3-eliminating-unnecessary-memory-traffic/ "Eliminating Unnecessary Memory Traffic") · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · **Part 5** · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
