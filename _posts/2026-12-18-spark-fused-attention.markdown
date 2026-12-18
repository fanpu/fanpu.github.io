---
title: "Spark 4/7 · What Should Attention Remember?"
date: 2026-12-18 12:04:00 +0800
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

*From 84 to 47 minutes on the DGX Spark · Outline 4 of 7*

## Which tokens share a key?

- Draw the ten permitted connections in a four-token sequence. Count how often the first and last keys are used.
- Group the tokens into tiles of two queries by two keys. If each tile transforms the keys it reads, how many times does it repeat the same calculation?

## What happens around FlashAttention?

- Trace the [merged query, key and value projection](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_merged_qkv.md) through the rotation that encodes position, the normalization of queries and keys, and the attention calculation.
- Mark which arrays cross from one kernel to the next. Move rotation and normalization inside attention and decide which values should survive until backward.

## The first design threw too much away

- Compare [recomputing and saving the transformed queries and keys](https://github.com/fanpu/spark-llm-kernels/blob/main/results/attention_bwd.md#a-first-design-that-recomputed-q-and-k-in-the-backward-job-180). Saving them cost about 0.39 ms per layer in the forward pass. How much repeated work did that remove in the two backward kernels?
- Separate the time to initialize gradient buffers from the arithmetic when reading the early measurements.

## Where did the 31.4 ms go?

- Split the [compiled profile](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_fused_attention.md) into forward and backward. Which phase accounts for most of the difference?
- Switch the whole fused attention path off and on. The two comparisons saved 31.85 and 30.99 ms per training step on this model. How much of that result can we attribute to saving queries and keys alone?

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · [2](/blog/2026/spark-cross-entropy/) · [3](/blog/2026/spark-mlp-recomputation/) · **Part 4** · [5](/blog/2026/spark-tensor-layouts/) · [6](/blog/2026/spark-scheduling/) · [7](/blog/2026/spark-numerical-agreement/)
