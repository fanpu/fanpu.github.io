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

### Learning rate

We train with learning rates from 0.000333 to 0.027, each three times the previous one. The default is 0.003.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_lr.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Five panels of training loss against training tokens, one per learning rate from 0.000333 to 0.027. All five drop steeply at first and then decline slowly. The 0.027 curve bends down more near the end."
    caption="Training loss during training, one panel per learning rate. Training loss is the raw value at each step, unsmoothed. The loss axis is logarithmic and the token axis is linear, and all panels share the same axes. One seed per setting."
%}

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_overlay_lr.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Training loss against training tokens for the five learning rates in one panel. For most of the run 0.027 is the highest line and 0.003 the lowest, and 0.000333 ends the highest."
    caption="The same runs in one panel, on the same axes and in the same colors. Training loss is the raw value at each step, unsmoothed. Where runs overlap, the ones with lower final loss are drawn on top."
%}

### Batch size

We train with batch sizes from 16 to 256 sequences, doubling each time. The default is 64. Every run sees the same
number of tokens, so a larger batch means fewer updates.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_batch.webp"
    class="z-depth-1"
    zoomable=true
    num=3
    alt="Five panels of training loss against training tokens, one per batch size from 16 to 256. The band of step-to-step variation is widest at batch size 16 and narrowest at 256. The initial drop takes more tokens at batch sizes 128 and 256."
    caption="Training loss during training, one panel per batch size. Training loss is the raw value at each step, unsmoothed. The loss axis is logarithmic and the token axis is linear, and all panels share the same axes. Each point is one step, so the smaller batch sizes have more points: 37,500 steps at batch size 16 and 2,344 at 256. One seed per setting."
%}

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_overlay_batch.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Training loss against training tokens for the five batch sizes in one panel. Early on, batch size 256 is the highest line and 128 the second highest. Later the bands overlap, with batch size 16 the widest."
    caption="The same runs in one panel, on the same axes and in the same colors. Training loss is the raw value at each step, unsmoothed. The smaller, noisier batch sizes are drawn underneath."
%}

### Learning rate schedule

The default schedule decays the learning rate linearly. We compare it against a cosine
decay, and against schedules that hold the learning rate flat and decay it only in the last 50% of training, only in the last 10%, or
not at all.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_schedule.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Five panels of training loss against training tokens, for linear decay, cosine decay, and flat schedules that decay in the last 50%, in the last 10%, or never. The run that decays in the last 10% levels off and then bends down when the decay starts. The run with no decay stays level to the end."
    caption="Training loss during training, one panel per learning rate schedule. All five start with the same short warmup to the same peak learning rate. Training loss is the raw value at each step, unsmoothed. The loss axis is logarithmic and the token axis is linear, and all panels share the same axes. One seed per setting."
%}

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_overlay_schedule.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Training loss against training tokens for the five schedules in one panel. The lines coincide at first and then separate, and the run with no decay ends the highest."
    caption="The same runs in one panel, on the same axes and in the same colors. Training loss is the raw value at each step, unsmoothed. Where runs overlap, the ones with lower final loss are drawn on top, so they cover the others early in training, when the runs are nearly identical."
%}

### Momentum

Adam doesn't step along the latest gradient directly. It keeps a running average of past
gradients, and $\beta_1$ sets how slowly that average forgets. We train with $\beta_1$ from
0, which uses only the latest gradient, up to 0.95.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_beta1.webp"
    class="z-depth-1"
    zoomable=true
    num=7
    alt="Five panels of training loss against training tokens, one per Adam beta1 value: 0, 0.5, 0.8, 0.9 and 0.95. All five drop steeply at first and then decline slowly. Beta1 0 drops more slowly and has two visible single-step spikes."
    caption="Training loss during training, one panel per Adam $\beta_1$. Training loss is the raw value at each step, unsmoothed. The loss axis is logarithmic and the token axis is linear, and all panels share the same axes. One seed per setting. $\beta_1=0.99$ is shown in the last section."
%}

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_overlay_beta1.webp"
    class="z-depth-1"
    zoomable=true
    num=8
    alt="Training loss against training tokens for the five beta1 values in one panel. Beta1 0 is the highest line and 0.5 the second highest, with the largest gaps early in training. The lines for 0.8, 0.9 and 0.95 nearly overlap."
    caption="The same runs in one panel, on the same axes and in the same colors. Training loss is the raw value at each step, unsmoothed. Where runs overlap, the ones with lower final loss are drawn on top."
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
