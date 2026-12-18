---
title: "Spark 6/7 · Why Split a Batch into 19, 17, 15 and 13?"
date: 2026-12-18 12:02:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "Two kernels finished closer together when we gave the first chunk six more sequences than the last. Did the layer run faster?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 6 of 7*

## Where does the waiting happen?

- Take 64 sequences. Before the feed-forward gate can process a sequence, the attention output projection has to finish it. Which work on the next sequence can already begin?
- Draw the overlap for four chunks of 16. The middle projection finished 103 microseconds after its paired gate on the first batch. Which chunk would you shrink?

## Try the chunks in both directions

- Compare equal chunks with 19, 17, 15, 13 and then 13, 15, 17, 19. Predict which schedule brings the two operations closest to finishing together.
- On the first test batch, the [median gap between finish times](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/gate_taper.md) was 92.6 microseconds with equal chunks, 10.1 with shrinking chunks and 178.4 with growing chunks. Check elapsed time separately. Shrinking chunks saved 0.141 ms per layer on that batch and 0.129 ms on the second.

## Can the same idea help attention?

- Return to the triangle of permitted token pairs. Place short and long tiles next to each other in the work queue.
- Compare [four pairs of training runs](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-alternating-attention-in-the-other-order). Alternating tiles cut the mean step from 292.57 to 291.70 ms. How much would we have predicted by timing attention alone?

## Which gains survived a full training step?

- Separate the [layer experiment](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/gate_taper.md) from the [combined change](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-grouped-attention-with-tapered-overlap-before-the-full-run). Grouping attention heads and changing the chunk sizes together saved 2.21 ms per update across four pairs.
- Follow the next batch back to the CPU. [Reusing one input buffer](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#select-the-full-run-input-path) saved another 0.68 ms per step. What does that buy over 9,375 updates?

---

[1](/blog/2026/spark-faster-kernels-slower-training/) · [2](/blog/2026/spark-cross-entropy/) · [3](/blog/2026/spark-mlp-recomputation/) · [4](/blog/2026/spark-fused-attention/) · [5](/blog/2026/spark-tensor-layouts/) · **Part 6** · [7](/blog/2026/spark-numerical-agreement/)
