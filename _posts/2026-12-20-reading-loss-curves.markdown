---
title: "Reading Loss Curves"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_5_hut.webp
cover_preview: mt_aspiring_5_hut_preview.webp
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

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p5a_beta1_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Four panels of loss against optimizer step for Adam beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99. The top row is validation loss and the bottom row is training loss. The left column shows the whole run, where the 0.99 line spikes several times and ends at a validation loss of 5.17 while the other five end between 2.93 and 3.01. The right column starts at step 2,000 and zooms in on those five, with an inset of the last steps for 0.8, 0.9 and 0.95."
    caption="Validation loss (top) and training loss (bottom) during training, one line per Adam $\beta_1$, shaded light (0) to dark (0.99). Left: the whole run, with steps on a log scale. Right: from step 2,000, zoomed in on the five values other than 0.99, which is above this range. The insets zoom in on the last steps of 0.8, 0.9 and 0.95, which nearly overlap. Training loss is averaged over the 94 steps between two validation evals. All runs use the default settings apart from $\beta_1$, with one seed each, and 0.9 is the default."
%}

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/ema_timescales.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=2
    alt="Weight of a past gradient in Adam's momentum, relative to the newest gradient, against its age from 0 to 30 steps, one line each for beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99, labeled with memories of 1, 2, 5, 10, 20 and 100 steps. The lines for 0 to 0.8 fall close to zero within about 20 steps, while 0.99 is still at 74% after 30 steps."
    caption="How much a past gradient counts in the momentum relative to the newest one, $\beta_1^k$ for a gradient from $k$ steps ago, one line per $\beta_1$, shaded light (0) to dark (0.99). Under each $\beta_1$ is its memory, $1/(1-\beta_1)$ steps, roughly how many recent batches the momentum averages over. Calculated from the momentum formula, not measured in a run."
%}
