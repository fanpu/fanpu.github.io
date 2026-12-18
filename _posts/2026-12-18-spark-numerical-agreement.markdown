---
title: "Spark 7/7 · Did We Train the Same Model?"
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

## Start by running the original twice

- Give both runs the same seed and the same batches. Track the gap in validation loss at all 100 evaluations. How much disagreement do we see before changing any code?
- Ask three separate questions. Does each operation compute the right answer? Do the weights follow the same path? Do the final models predict equally well?

## Can our tests catch a bug we planted?

- Compare outputs and gradients against a higher-precision reference. Check whether a kernel overwrote its inputs.
- Try [deliberately broken versions of RMSNorm](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#correctness-checks-jobs-94-95-111-and-112). Which errors would slip through if we watched only the training loss?

## How did one gradient change 58 weight tensors?

- Replay the first nonzero weight update from [two optimized runs](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#why-the-packed-rotary-step-changed-58-parameter-tensors). Only the embedding gradient differed before clipping. The global gradient norm moved from 17.570116 to 17.570114. How did that affect the single clipping multiplier applied to every layer?
- Give both runs the same multiplier for shrinking large gradients. Differences in 57 of the 58 tensors disappear. What still differs, and why?

## What does the 47-minute result establish?

- Compare [200-step trials across four seeds](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#compare-the-joint-head-with-the-original-across-four-seeds) of an earlier optimization with the [full run on seed 42](https://github.com/fanpu/spark-llm-kernels/blob/main/results/paired/hill42.md#time-and-quality).
- Score the two original checkpoints and the 47-minute checkpoint with the original evaluator. The optimized loss of 2.930698 falls between 2.930654 and 2.931339. How often do the models actually choose the same next token?
- Return to the [100 validation gaps](https://github.com/fanpu/spark-llm-kernels/tree/main/results/paired). Distinguish a close finish on one seed from evidence about other seeds or identical training trajectories.

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · [2](/blog/2026/spark-cross-entropy/) · [3](/blog/2026/spark-mlp-recomputation/) · [4](/blog/2026/spark-fused-attention/) · [5](/blog/2026/spark-tensor-layouts/) · [6](/blog/2026/spark-scheduling/) · **Part 7**
