---
title: "Training Nondeterminism"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_4_lakeside_trail.webp
cover_preview: mt_aspiring_4_lakeside_trail_preview.webp
caption: Mount Aspiring National Park, South Island, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

## Why Do Two Identical Runs Differ?

When a change to a training recipe improves the loss by 0.003, is that a real
improvement, or would you have gotten it just by running the same recipe again?
To answer this, we need to know how much the final loss varies between runs
where nothing meaningful has changed.

In a standard training run, there are three sources of randomness:

- **Initialization**: the model seed sets the starting weights
- **Data order**: the data seed sets the order in which training sequences are seen
- **Hardware nondeterminism**: floating point addition is not associative, so
  $(a + b) + c$ and $a + (b + c)$ can differ in the last few bits. Some GPU operations
  add numbers in an order that changes from run to run, so even two runs with the same
  seeds can drift apart

In this post, we measure how much the loss varies when all three change together,
how much each one contributes on its own, and whether the choice of
hyperparameters makes runs more or less noisy.

## Setup

We use the same default d8 recipe as the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), trained on 614.4M tokens.
To vary one source at a time, we change only the model seed, only the data seed, or
neither. As a control, we also train two runs with PyTorch's deterministic mode turned on,
which forces GPU operations to give the same result every time.

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variation.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=1
    alt="Two dot plots of final validation loss with one dot per run. Left: runs grouped by what differs between them. Varying all three sources, only the model seed, only the data seed or only the hardware each scatters the loss by a few thousandths, and the two deterministic runs are level. Right: runs grouped by setting, as loss minus the mean of the setting. The spread is widest at learning rate 0.009."
    caption="Final validation loss of repeated d8 runs, one dot per run. Left: default settings, grouped by what differs between the runs. The star is the default run, which shares its other seeds with the runs in those groups. Right: loss minus the mean of each setting, with the model and data seeds varied together."
%}

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_curves.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Left: validation loss minus the mean of ten runs against training tokens, with the runs that end highest and lowest highlighted. Right: standard deviation across the ten runs against training tokens on log axes, for training and validation loss. Both fall from above 0.01 early in training to below 0.005 at the end."
    caption="Loss during training for ten default d8 runs with different model and data seeds. Left: validation loss minus the mean of the ten runs. Right: standard deviation across the ten runs. Training loss is averaged over the steps between validations."
%}
