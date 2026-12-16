---
title: "Stacking Models with vmap"
layout: distill
tags: [machine-learning]
# cover: TODO(fanpu): pick a cover image
# cover_preview: TODO(fanpu)
# caption: TODO(fanpu)
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

I tested whether training several copies of a small language model as one
stacked model would be faster than training them one at a time on my DGX
Spark. It was not. With two or four models stacked, each model trained at
0.79x and 0.77x the speed of a single compiled model on torch 2.9.1, and at
0.67x with two models on torch 2.14.1. A profile shows why. `vmap` turns every
linear layer into a batched matrix multiply, which cuBLAS runs at about 21
TFLOPS on this GPU, against 50 to 60 TFLOPS for the same work done as plain
matrix multiplies.

## The question

I was running hyperparameter sweeps of a small transformer language model,
one run at a time, on a DGX Spark (one NVIDIA GB10 GPU with unified memory).
The model has 8 layers, width 512 and about 35M parameters. It trains on
batches of 64 sequences of 1,024 tokens, in bf16 mixed precision, compiled
with `torch.compile(mode="reduce-overhead")`.

The runs in a sweep see the same batches. So I wondered whether $K$ models
could train as one stacked model, with their matrix multiplies batched
together. This idea is called horizontal fusion, from HFTA ([Horizontally
Fused Training Array](https://arxiv.org/abs/2102.02344), Wang et al., MLSys 2021). In PyTorch it is model ensembling
with `torch.func.stack_module_state`, `functional_call` and `vmap`.

## Sharing a batch saves no arithmetic

The $K$ models share only the token IDs. From the embedding on, model $k$ has
its own activations $X_k$, so each linear layer computes $X_k W_k$ for every
$k$, and a stacked matrix multiply does $K$ times the work of one. Any speedup
has to come from GPU capacity that one model leaves idle.

Stacking also needs every run to have the same shapes and step counts. That
covers sweeps over learning rate, weight decay, Adam betas, schedule and seed.
It rules out sweeps over batch size or depth.

## Does one model leave the GPU idle?

A cheap check comes first. If one model leaves the GPU idle, a larger batch
should raise throughput. I timed the normal training code at four batch sizes,
with 200 timed steps after 20 discarded, eval time excluded, on torch 2.9.1.

<table class="data-table">
  <thead>
    <tr><th>Batch size</th><th>s/step</th><th>Tokens/s</th><th>vs batch 64</th><th>Peak GPU memory allocated (GiB)</th></tr>
  </thead>
  <tbody>
    <tr><td>16</td><td>0.1525</td><td>107,400</td><td>0.95x</td><td>3.9</td></tr>
    <tr><td>64</td><td>0.5783</td><td>113,300</td><td>1.00x</td><td>14.4</td></tr>
    <tr><td>128</td><td>1.1679</td><td>112,200</td><td>0.99x</td><td>28.3</td></tr>
    <tr><td>256</td><td>2.3110</td><td>113,400</td><td>1.00x</td><td>56.2</td></tr>
  </tbody>
</table>

Throughput is flat from batch 64 to 256, so one model at batch 64 already
saturates the GPU. An earlier profile of the same training step agrees. GPU
kernel time equaled the step time, split into fused elementwise kernels (47%),
matrix multiplies (39%), attention (11%) and the optimizer (2%).

## Stacking with vmap

To test stacking directly, I wrote a 152-line standalone script that stacks
$K$ copies of the model with `vmap` and feeds all $K$ the same batch of random
tokens. One step runs the forward pass, sums the $K$ losses, runs the backward
pass, clips gradients and takes a fused AdamW step. Each variant ran 10
warm-up steps and then 50 timed steps.

<table class="data-table">
  <thead>
    <tr><th>Variant</th><th>s/step</th><th>s/step per model</th><th>Speed per model vs compiled single model</th><th>Peak memory (GiB)</th></tr>
  </thead>
  <tbody>
    <tr><td>Single model, eager</td><td>1.477</td><td>1.477</td><td>0.39x</td><td>23.4</td></tr>
    <tr><td>Single model, compiled</td><td>0.581</td><td>0.581</td><td>1.00x</td><td>14.4</td></tr>
    <tr><td>Stacked $K=1$, compiled</td><td>0.587</td><td>0.587</td><td>0.99x</td><td>14.5</td></tr>
    <tr><td>Stacked $K=2$, eager</td><td>3.198</td><td>1.599</td><td>0.36x</td><td>46.7</td></tr>
    <tr><td>Stacked $K=2$, compiled</td><td>1.477</td><td>0.739</td><td>0.79x</td><td>28.9</td></tr>
    <tr><td>Stacked $K=4$, eager</td><td>6.582</td><td>1.645</td><td>0.35x</td><td>93.4</td></tr>
    <tr><td>Stacked $K=4$, compiled</td><td>3.004</td><td>0.751</td><td>0.77x</td><td>57.8</td></tr>
  </tbody>
</table>

The $K=1$ row shows that `vmap` itself costs about 1%. At $K=2$ and $K=4$,
stacking is 21% to 23% slower per model than training the models one after
another.

## Where the time goes

I reran the single model and $K=2$ on torch 2.14.1 with the profiler (30 timed
steps, kernel times averaged over 3 steps). The newer torch sped up the single
model (0.502 s/step) but not the stacked one (0.752 s/step per model), so the
penalty grew to 50% per model.

<table class="data-table">
  <thead>
    <tr><th>GPU kernel time (ms/step)</th><th>Single model</th><th>$K=2$ total</th><th>$K=2$ per model</th></tr>
  </thead>
  <tbody>
    <tr><td>Matrix multiply (<code>aten::mm</code>)</td><td>195.9</td><td>0</td><td>0</td></tr>
    <tr><td>Batched matrix multiply (<code>aten::bmm</code>)</td><td>0</td><td>780.3</td><td>390.2</td></tr>
    <tr><td>Fused elementwise and reductions</td><td>230.4</td><td>575.9</td><td>288.0</td></tr>
    <tr><td>Attention</td><td>57.1</td><td>112.2</td><td>56.1</td></tr>
    <tr><td>Embedding and indexing</td><td>9.7</td><td>19.7</td><td>9.8</td></tr>
    <tr><td>Optimizer</td><td>10.8</td><td>22.0</td><td>11.0</td></tr>
    <tr><td>Other</td><td>0.5</td><td>3.9</td><td>2.0</td></tr>
    <tr><td>Total</td><td>504</td><td>1514</td><td>757</td></tr>
  </tbody>
</table>

Each stacked model costs 253 ms more per step. Matrix multiplies account for
194 ms of that, about 77%. Under `vmap` every matrix multiply becomes
`aten::bmm`, whose top kernels are CUTLASS kernels with 32 × 32 and 64 × 64
tiles. The single model's `aten::mm` uses kernels with 128 × 208 and 128 × 256
tiles. The other 58 ms are fused elementwise kernels, including some with
`permute` and `transpose` in their names that the single model lacks.
Attention, embedding and the optimizer cost exactly $K$ times as much.

My unconfirmed guesses are that `vmap` moves the $K$ dimension to the front
and the compiler fuses that layout change into the norm and cast kernels, and
that cuBLAS's heuristics for batched bf16 on this GPU pick the small tiles.
Asking PyTorch to prefer cuBLASLt changed nothing.

## The roofline

Microbenchmarks give the GPU's ceilings. Copies and elementwise ops on 2 GiB
tensors move 225 to 230 GB/s (read plus written). An 8192³ bf16 matrix
multiply reaches 95.5 TFLOPS on torch 2.14.1. At the model's own shapes, the
batched multiply is the outlier.

<table class="data-table">
  <thead>
    <tr><th>Shape per model (torch 2.14.1, $K=2$)</th><th>Batched multiply (TFLOPS)</th><th>$K$ plain multiplies (TFLOPS)</th></tr>
  </thead>
  <tbody>
    <tr><td>65536 × 512 @ 512 × 512</td><td>21.2</td><td>53.4</td></tr>
    <tr><td>65536 × 512 @ 512 × 1792</td><td>20.7</td><td>60.3</td></tr>
    <tr><td>65536 × 1792 @ 1792 × 512</td><td>63.0</td><td>81.7</td></tr>
    <tr><td>65536 × 512 @ 512 × 4096</td><td>21.0</td><td>59.4</td></tr>
  </tbody>
</table>

The batched multiply runs at about 21 TFLOPS whenever the inner dimension is
512, on torch 2.9.1 as well. $K=4$ matched $K=2$ within 1 TFLOPS.

The single model is already near its roof. By my estimate, one step does
about 12.8 TFLOP of matrix multiplies ($6ND$ with $N = 30.4$M non-embedding
parameters and $D = 65{,}536$ tokens, plus the output head). In 195.9 ms that
is about 65 TFLOPS, within the 53 to 84 TFLOPS plain multiplies reach at these
shapes. I did not measure the bytes the elementwise kernels move, so I cannot
place them against the bandwidth ceiling. Since the matrix multiplies have
little headroom and everything else scales with $K$, I expect stacking with
plain multiplies would at best match training one model at a time.

## Two things that broke

Under `vmap` with autocast, `scaled_dot_product_attention` failed with a dtype
mismatch ("query float, key float, value BFloat16"). The model normalizes
queries and keys in fp32, and autocast's usual cast did not happen under
`vmap`. Casting q, k and v before the call fixed it.

At $K \geq 2$, `torch.compile` failed with `ptxas fatal: Value 'sm_121a' is
not defined`, because Triton 3.5.1's bundled ptxas does not know the Spark's
GPU. Pointing `TRITON_PTXAS_PATH` at the system CUDA 13.0 ptxas fixed it.

## Limits

This is one model size on one machine, with torch 2.9.1 and 2.14.1. The
stacked script uses a simplified optimizer, with uniform weight decay and one
learning rate shared by all $K$ models, and it timed only 30 to 50 steps. I did
not try $K$ plain multiplies in place of the batched one, or max-autotune's
Triton kernels for it. HFTA-style speedups are reported for small models that
underuse the GPU. This test says nothing about those.

## What I measured

On the Spark, one copy of this 35M-parameter model at batch 64 already keeps
the GPU busy, and larger batches do not raise throughput. Stacking two or four
copies with `vmap` and `torch.compile` trained each model at 0.79x and 0.77x
the speed of training it alone on torch 2.9.1, and two copies at 0.67x on
torch 2.14.1. About 77% of the extra time is batched matrix multiplies, at
about 21 TFLOPS against 50 to 60 as plain multiplies. The rest is extra fused
elementwise kernels.

TODO(fanpu): your conclusion
