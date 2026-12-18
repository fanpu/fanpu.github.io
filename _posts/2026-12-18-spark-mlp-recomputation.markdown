---
title: "Spark 3/7 · When Doing More Math Saves Time"
date: 2026-12-18 12:05:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Recomputing two projections in the backward pass cut peak GPU allocation by 3.5 GiB. It also made training faster."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 3 of 7*

## What does the feed-forward layer leave behind?

- Trace one token through the two projections in the transformer’s feed-forward network (MLP). One projection controls how much of the other gets through the gate.
- Follow the same token backward. Which values does the derivative of the gate need? Where would PyTorch normally keep them?

## Two tensors worth 3.5 GiB

- Count the bytes in one temporary array of 65,536 rows and 1,792 columns at two bytes per entry. Multiply 224 MiB by two projections and eight layers.
- Compare [fusing the gate into the matrix multiplication](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_gated_mlp.md) with the further decision to discard both projections. What must we still save?

## Predict the cost of doing the work twice

- Sketch the two backward passes side by side. One reads saved values. The other reconstructs them from the layer input and weights.
- In the [compiled training profile](https://github.com/fanpu/spark-llm-kernels/blob/main/results/gated_v2.md#p-recompute-the-pre-activations-in-the-gated-backward), the backward kernel did three times the arithmetic. Its total time per step went from 37.31 to 37.75 ms. Where did the forward pass save time?

## Did the arithmetic change the answer?

- Check the reconstructed values and the gradients of the input and three weight matrices bit for bit. Explain why the order of additions matters.
- Compare the two 200-step timings. Recomputing saved about 13 ms per step in both trials. When might the same choice backfire in attention?

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · [2](/blog/2026/spark-cross-entropy/) · **Part 3** · [4](/blog/2026/spark-fused-attention/) · [5](/blog/2026/spark-tensor-layouts/) · [6](/blog/2026/spark-scheduling/) · [7](/blog/2026/spark-numerical-agreement/)
