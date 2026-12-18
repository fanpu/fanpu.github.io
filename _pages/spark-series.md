---
layout: page
title: "Optimizing LLM Training on DGX Spark"
description: "Proposed series · 14 short posts · 5–10 minutes each"
permalink: /spark-series/
published: false
sitemap: false
nav: false
_styles: |
  .post {max-width:700px;margin:1.5rem auto 4rem}
  .post-header {padding-bottom:.5rem;border-bottom:1px solid var(--global-divider-color)}
  .post-title {font-weight:650;letter-spacing:-.032em;line-height:1.14}
  .post article {font:18px/1.55 Georgia,serif}
  .post article h2 {font:650 1.45rem/1.28 system-ui,sans-serif;margin:2.2rem 0 1rem;border-bottom:1px solid var(--global-divider-color);padding-bottom:.65rem;letter-spacing:-.02em}
  .post article h3 {font:600 1.06rem/1.4 system-ui,sans-serif;margin:1.3rem 0 .28rem}
  .post article a {color:#125a8a;text-decoration:underline;text-underline-offset:3px}
  .post article code {font-size:.86em;color:inherit;background:rgba(129,155,184,.13)}
  html[data-theme="dark"] .post article a {color:#97cff7}
  @media(max-width:600px){.post article{font-size:17px}.post-title{font-size:2rem}}
---

How did we cut training time on one DGX Spark from **83 minutes 59 seconds
to 47 minutes**? Each post follows one decision we made along the way.
The measurements below come from different stages of the project.
Adding the individual savings would count some of the same work twice.

[Read the new Part 1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/).
The later entries are proposed topics.

## Following a query through the GPU

### 1. Finding Opportunities for Kernel Fusion

The same three lines of PyTorch launch one kernel in layer 1 and four in layer 2. What do the extra kernels pass to one another? Follow one query from an Nsight Systems trace to a 128 MiB buffer in the compiler output.

### 2. What Should We Save for Backward?

Fusing the forward kernels removes a read. Removing the write takes a second decision. Walk through a 64-coordinate Triton program that saves one normalization factor per row and repeats the rotation later.

### 3. How One Scalar Put a Kernel in Double Precision

The compiler passed a small constant in FP64. Follow its type through the generated code and change just that one cast. The eight forward calls fell from 13.44 to 10.97 ms in total.

## Working with matrix multiplications

### 4. Where Does Fusion Have to Stop?

One GPU program can apply the MLP gate as soon as it finishes two matching tiles. The next projection needs contributions from 28 tiles. A four-feature example shows where the boundary falls.

### 5. The Gradient We Converted Twice

Two matrix products need the same gradient in different layouts. Giving them different views of one BF16 buffer removed eight conversions and saved about 6.6 ms per step.

### 6. Why 16 More Matrix Multiplications Made Training Faster

The MLP expands a 64 MiB input into two projections totaling 448 MiB. Rebuilding them from the input in a tuned kernel saved about 13 ms per step and 3.5 GiB of peak memory. Estimate the cost of both options before seeing the timings.

### 7. When Turning a Tile Sideways Changes the Winner

Both tiles contain 8,192 outputs. With the same loop settings, the 64 × 128 version took 6.17 ms and the 128 × 64 version took 4.81 ms. Reading the saved values took 5.06 ms. Trying only the first tile would have reversed our conclusion.

## Moving less data and overlapping work

### 8. When Recomputing Attention Gets Expensive

Draw causal attention for four tokens and count how many queries use the first key. That repeated use changes the calculation from Part 6. Here it paid to save the transformed queries and keys.

### 9. Cross-Entropy in One Pass

For a vocabulary of four words, which numbers determine the loss? Scale the example to 4,096 words and see why keeping an unused position with zero gradient can avoid copying almost 512 MiB of scores.

### 10. Two Slower Matrix Products, One Faster Step

Both output-layer gradient products got slower when we taught them to reconstruct the score gradient as they loaded it. Eliminating a separate pass still saved 2.77 and 3.53 ms per step in paired runs.

### 11. Moving Fewer Bits Without Losing Precision

Most exponents in the residual stream fit into four bits relative to a shared base. Decode one ordinary value and one exception by hand. Then check whether the packed and unpacked training runs produced identical final weights.

### 12. Why We Split a Batch into 19, 17, 15 and 13

The next operation can begin as soon as part of the batch is ready. Compare equal groups, shrinking groups and the same groups in reverse to see how their order changes the time spent waiting.

## Checking the training result

### 13. How One Gradient Changed 58 Weight Tensors

Two runs disagreed on one gradient before clipping. The shared clipping factor carried the difference to 57 other tensors. A replay with a fixed factor isolates the cause.

### 14. Did the 47-Minute Run Train the Same Model?

How much do two original runs agree with each other? Score the three checkpoints with one evaluator. On the full-run seed, next-token agreement was 78.06% between the originals and 78.01% between the optimized run and an original.
