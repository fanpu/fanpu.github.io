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
