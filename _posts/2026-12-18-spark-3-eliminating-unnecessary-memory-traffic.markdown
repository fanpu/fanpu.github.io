---
title: "Spark 3/7 · Eliminating Unnecessary Memory Traffic"
date: 2026-12-18 12:05:00 +0800
published: false
layout: distill
tags: [machine-learning]
class: post-template
author: fanpu
giscus_comments: true
description: "How can we move fewer bytes between kernels and still recover every bit of a 32-bit value?"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
---

*From 84 to 47 minutes on the DGX Spark · Outline 3 of 7*

## Why keep all 32 bits?

- Pick one value in the running sum that passes between layers. Lowering its precision can change the next layer. Could we move fewer bits and still recover the exact value?

## A four-bit shortcut

- Nearby values often have similar exponents. In [one example](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/residual28.md), store the difference between exponent 127 and a shared base of 115. The code is 12. Reserve code 15 for exceptions.
- On one validation batch, 0.0296% of values needed a separate lookup. Why did the extra storage increase reserved capacity by 192 MiB?

## Did the saved traffic pay for unpacking?

- Estimate 2.60 ms per update from the addresses touched and [memory bandwidth](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#roofline-pasar-job-66), before packing costs.
- In [two paired trials](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-packing-alone-with-the-embedding-scale-reduction-fixed-at-four-warps), packing saved **2.00 ms per update** on average. With the order of addition fixed, all 200 losses and the final weight hashes matched within each pair.

---

[1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/ "Finding Opportunities for Kernel Fusion") · [2](/blog/2026/spark-2-optimizing-the-mlp/ "Optimizing the MLP") · **Part 3** · [4](/blog/2026/spark-4-optimizing-the-output-layer/ "Optimizing the Output Layer") · [5](/blog/2026/spark-5-optimizing-attention/ "Optimizing Attention") · [6](/blog/2026/spark-6-closing-the-remaining-gap/ "Closing the Remaining Gap") · [7](/blog/2026/spark-7-verifying-correctness/ "Verifying Correctness")
