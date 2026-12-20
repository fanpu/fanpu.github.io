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

The loss curve is usually the first thing we look at when training a model, and often the
only thing. To tell from it that a run is in trouble, we first need to know what a normal
one looks like.

A loss curve has structure at two scales. At the macro scale, there is the overall path the loss takes
from the start of training to the end. At the micro scale, there are the small
fluctuations from one step to the next, and the occasional spike. In this post, we look at
which hyperparameters change each of them, and then at what separates a healthy run from an
unhealthy one.

Unless stated otherwise, each run uses the default d8 recipe from the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), with one
hyperparameter changed at a time. Many of the runs are the same ones as in that post. There, we
mostly compared their final losses, and here we look at how they got there.

## What Changes the Overall Shape?

Do loss curves generally follow a predictable shape, and which hyperparameters change it?
We look at four of them:

- **Learning rate:** how far each update moves the weights
- **Batch size:** how many sequences each gradient is averaged over
- **Learning rate schedule:** how the learning rate changes over the run
- **Momentum ($\beta_1$):** how many past gradients each update averages over

### Learning rate, batch size and schedule

### Momentum

Adam doesn't step along the latest gradient directly. It keeps a running average of past
gradients, and $\beta_1$ sets how slowly that average forgets. We train with $\beta_1$ from
0, which uses only the latest gradient, up to 0.99.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p5a_beta1_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Four panels of loss against optimizer step for Adam beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99. The top row is validation loss and the bottom row is training loss. The left column shows the whole run, where the 0.99 line spikes several times and ends at a validation loss of 5.17 while the other five end between 2.93 and 3.01. The right column starts at step 2,000 and zooms in on those five, with an inset of the last steps for 0.8, 0.9 and 0.95."
    caption="Validation loss (top) and training loss (bottom) during training, one line per Adam $\beta_1$, shaded light (0) to dark (0.99). Left: the whole run, with steps on a log scale. Right: from step 2,000, zoomed in on the five values other than 0.99, which is above this range. The insets zoom in on the last steps of 0.8, 0.9 and 0.95, which nearly overlap. Training loss is averaged over the 94 steps between two validation evals. All runs use the default settings apart from $\beta_1$, with one seed each, and 0.9 is the default."
%}

The average has a memory of roughly $1/(1-\beta_1)$ steps, which is 10 steps at the default
of 0.9 and 100 steps at 0.99.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/ema_timescales.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Weight of a past gradient in Adam's momentum, relative to the newest gradient, against its age from 0 to 30 steps, one line each for beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99, labeled with memories of 1, 2, 5, 10, 20 and 100 steps. The lines for 0 to 0.8 fall close to zero within about 20 steps, while 0.99 is still at 74% after 30 steps."
    caption="How much a past gradient counts in the momentum relative to the newest one, $\beta_1^k$ for a gradient from $k$ steps ago, one line per $\beta_1$, shaded light (0) to dark (0.99). Under each $\beta_1$ is its memory, $1/(1-\beta_1)$ steps, roughly how many recent batches the momentum averages over. Calculated from the momentum formula, not measured in a run."
%}

## What Makes a Loss Curve Smooth?

We now zoom in to the fluctuations between steps. The training loss at each step is measured on a
different batch, so it would move up and down even if the weights stayed
fixed. A larger batch averages over more sequences, which should make the curve smoother. Is
batch size the only hyperparameter that matters here?

To find out, we measure how much the training loss fluctuates around its own trend, and
compare it across the same four hyperparameters.

## What Do Good and Bad Training Look Like?

Finally, we look at a run that went wrong. With $\beta_1=0.99$, the loss
jumped several times and never recovered, so we compare it against the default
$\beta_1=0.9$.

The loss only tells us that something broke. To see what was happening inside the model, we
also look at the size of its gradients and activations. Both are measured as the root mean square (RMS),
which is the typical magnitude of an entry. Do they show a problem before the loss does?
