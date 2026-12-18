---
title: "Spark 1/7 · When Faster Kernels Make Training Slower"
date: 2026-12-18 12:07:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "A replacement for RMSNorm ran 1.57× faster on its own. Why did a training step take 25.7% longer?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 1 of 7*

## Where did the 37 minutes go?

- Compare [two full runs](https://github.com/fanpu/spark-llm-kernels/blob/main/results/paired/hill42.md) of the same eight-layer transformer. Both ran 9,375 updates and 100 validations, including time for compilation and checkpointing.
- Zoom in on one line of PyTorch. Which GPU operations, or *kernels*, actually run when we normalize a row of activations?

## Would you ship the faster kernel?

- Time the original normalization and its [Liger replacement](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#hand-written-triton-kernels-jobs-86-to-91) on the same inputs, including backward. Predict what happens when we swap it into every layer.
- Compare 200 timed steps. The original took 504 ms per step and the replacement took 634 ms. Try the same comparison with the MLP gate.

## What did the compiler already combine?

- Read the [generated code](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#is-the-rms-norm-silu-gate-or-rotary-fused-with-its-neighbors) for the original model. Trace the residual addition, normalization and precision conversion through a single kernel.
- Distinguish two possible explanations for the slowdown. Did swapping kernels break that fusion? Did the standalone benchmark include extra copies? What measurement would separate them?

## Where fusion paid off

- Follow the queries and keys through rotation and normalization. Which temporary tensor disappears if one kernel handles both operations?
- Switch [that kernel](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_rotary_qknorm.md#timing-in-the-model-job-145) off and back on. The measured difference was 36.5 ms per step.

Optional background on [GPU performance](https://horace.io/brrr_intro.html) and [reading a PyTorch trace](https://huggingface.co/blog/torch-profiler).

---

**Part 1** · [2](/blog/2026/spark-cross-entropy/) · [3](/blog/2026/spark-mlp-recomputation/) · [4](/blog/2026/spark-fused-attention/) · [5](/blog/2026/spark-tensor-layouts/) · [6](/blog/2026/spark-scheduling/) · [7](/blog/2026/spark-numerical-agreement/)
