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
    alt="Six panels of training loss against training tokens. Five show one learning rate each, from 0.000333 to 0.027, and the last overlays them. All five curves drop steeply at first and then decline slowly. For most of the run 0.027 is the highest, and it bends down more near the end."
    caption="Training loss at five learning rates, one run per panel. The loss is the raw value at each step, unsmoothed. The loss axis is logarithmic, and all panels share the same axes. The last panel overlays all five in the same colors, with the runs that end at a lower loss drawn on top. One seed per setting."
%}

### Batch size

We train with batch sizes from 16 to 256 sequences, doubling each time. The default is 64. Every run sees the same
number of tokens, so a larger batch means fewer updates.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_batch.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Six panels of training loss against training tokens. Five show one batch size each, from 16 to 256, and the last overlays them. The band of step-to-step variation is widest at batch size 16 and narrowest at 256. The initial drop takes more tokens at batch sizes 128 and 256."
    caption="Training loss at five batch sizes, one run per panel. The loss is the raw value at each step, unsmoothed. The loss axis is logarithmic, and all panels share the same axes. Each point is one step, so the runs have from 37,500 points at batch size 16 down to 2,344 at 256. The last panel overlays all five in the same colors, with the larger batch sizes drawn on top. One seed per setting."
%}

### Learning rate schedule

The default schedule decays the learning rate linearly. We compare it against a cosine
decay, and against schedules that hold the learning rate flat and decay it only in the last 50% of training, only in the last 10%, or
not at all.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_schedule.webp"
    class="z-depth-1"
    zoomable=true
    num=3
    alt="Six panels of training loss against training tokens. Five show one schedule each: linear decay, cosine decay, and flat schedules that decay in the last 50%, in the last 10%, or never. The last overlays them. The run that decays in the last 10% levels off and then bends down when the decay starts. The run with no decay stays nearly level to the end."
    caption="Training loss under five learning rate schedules, one run per panel. All five start with the same short warmup to the same peak learning rate. The loss is the raw value at each step, unsmoothed. The loss axis is logarithmic, and all panels share the same axes. The last panel overlays all five in the same colors, with the runs that end at a lower loss drawn on top. They nearly coincide early in training, so there only the top one is visible. One seed per setting."
%}

### Momentum

Adam doesn't step along the latest gradient directly. It keeps a running average of past
gradients, and $\beta_1$ sets how slowly that average forgets. We train with $\beta_1$ from
0, which uses only the latest gradient, up to 0.95.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_shape_beta1.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Six panels of training loss against training tokens. Five show one Adam beta1 value each, 0, 0.5, 0.8, 0.9 and 0.95, and the last overlays them. Beta1 0 drops the slowest and has two visible single-step spikes. The curves for 0.8, 0.9 and 0.95 nearly coincide."
    caption="Training loss at five values of Adam $\beta_1$, one run per panel. The loss is the raw value at each step, unsmoothed. The loss axis is logarithmic, and all panels share the same axes. The last panel overlays all five in the same colors, with the runs that end at a lower loss drawn on top. One seed per setting. $\beta_1=0.99$ is shown in the last section."
%}

## What Makes a Loss Curve Smooth?

We now zoom in to the fluctuations between steps. The training loss at each step is measured on a
different batch, so it would move up and down even if the weights stayed
fixed. A larger batch averages over more sequences, which should make the curve smoother. Is
batch size the only hyperparameter that matters here?

To find out, we measure how much the training loss fluctuates around its own trend, and
compare it across the same four hyperparameters.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_smoothness.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Four rows of panels, for learning rate, batch size, learning rate schedule and Adam beta1. On the left, the step-to-step variation in training loss is about 0.04 at every learning rate, schedule and beta1, and falls from 0.080 at batch size 16 to 0.021 at 256, along a line proportional to one over the square root of the batch size. On the right, raw loss traces of three runs per row. The traces in the learning rate, schedule and beta1 rows have nearly the same zigzag at different heights."
    caption="How much the training loss changes from one step to the next. Left: the standard deviation of the change in loss between consecutive steps, divided by $\sqrt{2}$, over the second half of training. If each step's loss were a slow trend plus independent noise, this would be the standard deviation of that noise. Stars mark the default, and the gray line is proportional to $1/\sqrt{\text{batch size}}$ and passes through it. Right: the raw loss of three runs per row over the same stretch of 6.6M tokens, starting three quarters of the way through training. One dot is one step, so the stretch is 100 steps at batch size 64, 400 at 16 and 25 at 256. Every panel on the right spans 0.6 in loss. One seed per setting. $\beta_1=0.99$, which ended at a much higher loss, is left out."
%}

Among these four hyperparameters, only batch size changes how smooth the curve is. The variation falls from 0.080 at batch size 16 to
0.021 at 256, close to the $1/\sqrt{\text{batch size}}$ we would expect from averaging independent
sequences. At batch size 64, it stays around 0.04 for every learning rate, schedule and $\beta_1$ shown here.

The close-ups show why. At batch size 64, the runs wiggle in nearly the same pattern, because they all see the
same batches in the same order. Some batches are simply harder than others, and the loss goes up on those whatever the
other hyperparameters are.

## What Do Good and Bad Training Look Like?

Finally, we look back at all our past runs for curves that don't look like the default's. We compared 201 runs
against the default run of the same model size and number of tokens. Few of them have a truly different
shape. Most settings only move the curve up or down, or stretch out the early drop. The figure below shows the default and seven of the
exceptions. These include some where we changed several hyperparameters at once.

{% include figure.liquid
    path="/assets/img/posts/loss_curves/p5_unusual_runs.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Eight panels of raw training loss against optimizer step on a shared log loss axis: the default d8 run, Adam beta1 0.99, learning rate 0.009 with weight decay 1 without and with warmup, learning rate 0.03 without warmup or clipping, SGD, 20,000 sequences repeated 30 times, and learning rate 0.009 with seed 10."
    caption="Training loss of eight d8 runs, one per panel, at batch size 64 and about 9,375 steps. The loss is the raw value at every step, unsmoothed, on a log axis shared by all panels. The gray panel is the default (AdamW, learning rate 0.003, weight decay 0.1, $\beta_1=0.9$, 1% warmup, linear decay, gradient clipping at 1). Titles give what changed. The two weight decay 1 runs also hold the learning rate constant until it decays over the last 20% of training. In the repeated-data run, the last batch of each epoch has 32 sequences instead of 64. One seed per setting."
%}

**A healthy run** drops quickly, then declines slowly and smoothly inside a steady band of noise. All 34 repeats of
the default recipe look like this. The width of the band mostly reflects the batch size, so a
noisy curve is not a bad sign by itself.

**Jumps that last many steps** are the clearest sign of trouble. With $\beta_1=0.99$, the loss recovered from its early
jumps, but after step 3,845 it climbed from about 3.9 to 14.4 and never got back. With a learning rate of 0.009, weight decay
of 1 and no warmup, the loss jumped about 13 times and recovered each time. The same recipe with 3% warmup had no jumps at
all, which suggests that warmup can matter long after it ends.

**A plateau** can have different causes. In that run with warmup, the loss barely moved from
step 2,000 to 7,400, then fell once the learning rate started to decay. This suggests that the high learning rate and
weight decay were holding it up. With SGD, the loss got stuck near 6.6 and stayed there to the end. We only tried SGD at one
learning rate, so we can't say whether a better one would fix it.

**Not everything that looks bad is bad.** With a learning rate of 0.03 and neither warmup nor gradient clipping, the loss shot up to
19.6 at step 4. It still finished at a validation loss of 3.037, close to the 3.017 of the same run with both. The
four-step spike in the last panel also did no visible harm.

**Not everything that looks good is good.** When we repeat the same 20,000 sequences 30 times, the training loss falls well
below the default's. However, the validation loss reached its lowest point of 3.50 around step 1,410 and then rose to
4.59, because the model was memorizing its training data. The training curve alone doesn't show this. The regular dips are
harmless, and come from a smaller batch at the end of each epoch.
