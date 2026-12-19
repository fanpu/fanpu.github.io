---
title: "Scaling Laws with Limited Compute"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_2_trail_into_cloud.webp
cover_preview: mt_aspiring_2_trail_into_cloud_preview.webp
caption: Routeburn Track, Otago, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

## Setup

The context and architecture follow [Stanford CS 312: Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Every run keeps the default recipe from the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/)
except for the settings named in each experiment. Every run sees the same
600,000 sequences of 1,024 tokens (614.4M tokens), and only the model changes
along a scaling curve.

The model ladder sets the number of layers to the depth and the hidden size to
$64 \times \text{depth}$. Training compute is $C \approx 6ND$, where $N$ is the
non-embedding parameter count and $D$ the number of training tokens, and
$N \approx 14.5 \times \text{depth} \times \text{width}^2$. With $D$ fixed,
compute relative to d8 is $(\text{depth}/8)^3$.

| Model | Width | $N$ (millions) | Compute relative to d8 | Cost per run on Modal |
|---|---|---|---|---|
| d4 | 256 | 3.80 | 0.125 | \$0.38 |
| d5 | 320 | 7.42 | 0.244 | \$0.40 |
| d6 | 384 | 12.83 | 0.422 | \$0.59 |
| d7 | 448 | 20.37 | 0.670 | \$0.73 |
| d8 | 512 | 30.41 | 1.000 | \$0.81 |
| d9 | 576 | 43.30 | 1.424 | \$1.17 |
{: .data-table}

<p class="table-caption"><b>Table 1.</b> The model ladder. Costs are for one run on 614.4M tokens.</p>

All losses below are the validation loss at the end of training, from one seed each.

## Four scaling recipes

Four recipes are trained from d4 to d9. Each is fit to
$L = aC^{-\alpha} + \epsilon$ on d4 to d7, and d8 and d9 are held out to check
the fit.

| Recipe | Peak LR | Schedule | Dropout |
|---|---|---|---|
| Baseline | 0.003 | Linear decay | 0 |
| Constant LR | 0.003 | Constant, with no warmup | 0 |
| Dropout 0.2 | 0.003 | Linear decay | 0.2 |
| LR 0.03 | 0.03 | Linear decay | 0 |
{: .data-table}

<p class="table-caption"><b>Table 2.</b> The four recipes. Everything else is the default recipe.</p>

| Recipe | d4 | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|
| Baseline | 3.290 | 3.155 | 3.056 | 2.985 | 2.925 | 2.883 |
| Constant LR | 3.423 | 3.328 | 3.248 | 3.217 | 3.170 | 3.119 |
| Dropout 0.2 | 3.447 | 3.325 | 3.216 | 3.130 | 3.061 | 3.003 |
| LR 0.03 | 3.320 | 3.202 | 3.106 | 3.063 | 3.017 | 2.978 |
{: .data-table}

<p class="table-caption"><b>Table 3.</b> Final validation loss of each recipe.</p>

Each recipe is fit on d4 to d7 in two ways, with $\epsilon$ free and with
$\epsilon = 0$. d20 is at 15.6 times the compute of d8.

| Recipe | Fit | $\alpha$ | $\epsilon$ | d8 | d9 | d20 |
|---|---|---|---|---|---|---|
| Baseline | $\epsilon$ free | 0.229 | 2.331 | 2.927 | 2.881 | 2.649 |
| Baseline | $\epsilon = 0$ | 0.058 | 0 | 2.911 | 2.852 | 2.481 |
| Constant LR | $\epsilon$ free | 0.432 | 3.016 | 3.182 | 3.158 | 3.066 |
| Constant LR | $\epsilon = 0$ | 0.038 | 0 | 3.157 | 3.115 | 2.844 |
| Dropout 0.2 | both (best $\epsilon$ is 0) | 0.058 | 0 | 3.060 | 2.999 | 2.612 |
| LR 0.03 | $\epsilon$ free | 0.406 | 2.791 | 3.019 | 2.989 | 2.866 |
| LR 0.03 | $\epsilon = 0$ | 0.049 | 0 | 2.991 | 2.940 | 2.614 |
{: .data-table}

<p class="table-caption"><b>Table 4.</b> Fitted parameters and the losses each fit predicts at d8, d9 and d20.</p>

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2a_scaling.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Final validation loss against training FLOPs on a log scale, from d4 to d9, for the baseline, constant LR, dropout 0.2 and LR 0.03 recipes, with two fitted curves per recipe: one fit to d4 to d7 and one fit to all six depths."
    caption="Final validation loss from d4 to d9 against training FLOPs (6ND). Wide pale lines are fit to d4 to d7 (filled points), with d8 and d9 (hollow points) held out. Dashed lines are fit to all six depths."
%}

## Changing the slope

These runs look for changes that alter the slope of the scaling curve while
keeping it a power law, along both the model axis and the data axis.

**Batch size 256.** The baseline with batch size 256 in place of 64, from d4 to
d8. With the same tokens, this takes a quarter of the optimizer steps.

| | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| Batch size 256 | 3.361 | 3.231 | 3.132 | 3.060 | 3.020 |
| Baseline (batch size 64) | 3.290 | 3.155 | 3.056 | 2.985 | 2.925 |
| Gap | 0.071 | 0.076 | 0.076 | 0.075 | 0.095 |
{: .data-table}

<p class="table-caption"><b>Table 5.</b> Final validation loss at batch size 256 and batch size 64. Figure 3 plots the gap.</p>

**More training tokens at d6.** d6 trained on a quarter, half, one and two times
the default tokens, with linear decay and with a constant LR.

| Training tokens | 154M | 307M | 614M | 1.23B |
|---|---|---|---|---|
| Linear decay | 3.329 | 3.165 | 3.056 | 2.978 |
| Constant LR | 3.470 | 3.331 | 3.248 | 3.191 |
| Gap | 0.141 | 0.166 | 0.192 | 0.213 |
{: .data-table}

<p class="table-caption"><b>Table 6.</b> Final validation loss at d6 against training tokens.</p>

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_data_d6.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=2
    alt="Final validation loss of d6 against training tokens from 154M to 1.23B, for linear decay and constant LR."
    caption="Final validation loss of d6 against training tokens, with linear decay and with a constant LR."
%}

## Breaking the scaling law

These runs look for changes that move the loss far from a power law.

**LR 0.1.** The baseline with a peak LR of 0.1, from d4 to d9.

| | d4 | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|
| LR 0.1 | 3.383 | 3.306 | 3.227 | 3.191 | 3.152 | 3.155 |
| Gap to baseline | 0.093 | 0.151 | 0.171 | 0.206 | 0.227 | 0.272 |
{: .data-table}

<p class="table-caption"><b>Table 7.</b> Final validation loss at LR 0.1.</p>

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_gap_to_baseline.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Final validation loss minus the baseline's against model size, for LR 0.1, LR 0.03 and batch size 256."
    caption="Gap in final validation loss to the baseline at each model size, for LR 0.1, LR 0.03 and batch size 256."
%}

**LR 0.03 with no warmup and no gradient clipping.** The LR 0.03 recipe with
both protections against a high LR removed, from d4 to d8.

| | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| No warmup, no clipping | 3.326 | 3.202 | 3.138 | 3.061 | 3.037 |
| LR 0.03 | 3.320 | 3.202 | 3.106 | 3.063 | 3.017 |
| Difference | 0.006 | 0.000 | 0.032 | −0.002 | 0.020 |
{: .data-table}

<p class="table-caption"><b>Table 8.</b> Final validation loss at LR 0.03, with and without warmup and gradient clipping.</p>

**SGD.** SGD in place of AdamW, at the AdamW learning rate of 0.003.

| | d4 | d6 | d8 | d9 |
|---|---|---|---|---|
| SGD | 6.586 | 6.596 | 6.653 | 6.615 |
{: .data-table}

<p class="table-caption"><b>Table 9.</b> Final validation loss with SGD at LR 0.003.</p>

**Repeating a small dataset.** 20,000 sequences repeated for 30 epochs, from d4
to d8. This is the same number of training tokens as the baseline, within 15
optimizer steps, drawn from a thirtieth of the data.

| | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| 20,000 sequences, 30 epochs | 3.580 | 3.699 | 3.908 | 4.194 | 4.585 |
| 600,000 sequences, 1 epoch | 3.290 | 3.155 | 3.056 | 2.985 | 2.925 |
{: .data-table}

<p class="table-caption"><b>Table 10.</b> Final validation loss when repeating 20,000 sequences, against the baseline.</p>

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_repeat.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=4
    alt="Final validation loss against model size from d4 to d8, for 20,000 sequences repeated 30 times and for 600,000 sequences seen once."
    caption="Final validation loss against model size, for 20,000 sequences repeated for 30 epochs and for 600,000 sequences seen once."
%}
