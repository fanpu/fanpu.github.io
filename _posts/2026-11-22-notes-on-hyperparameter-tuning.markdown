---
title: "Notes on Hyperparameter Tuning"
layout: distill
tags: [machine-learning]
cover: sognefjord_low_cloud.webp
cover_preview: sognefjord_low_cloud.webp
caption: Sognefjord, Vestland, Norway
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

These are notes from my investigation into hyperparameter tuning, largely
inspired by
[Stanford CS 312: Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).

The broad goals of this investigation is to understand the importance of each hyperparameter, and how they
interact with each other. This includes: 

- Learning rate
- Weight decay
- Warmup fraction
- Batch size
- LR schedule
- Adam betas
- Grad clipping
- Final LR

## Setup

Each run trains a decoder-only transformer, varying the hyperparameters, and
the runs are compute-matched. Table 1 lists the default recipe.

These are trained on H100s, with a cost of around $0.8 for the default run on Modal.

<table class="data-table">
  <thead>
    <tr><th>Setting</th><th>Default</th></tr>
  </thead>
  <tbody>
    <tr><td>Layers</td><td>8</td></tr>
    <tr><td>Hidden size</td><td>512</td></tr>
    <tr><td>Training sequences</td><td>600k</td></tr>
    <tr><td>Sequence length (tokens)</td><td>1,024</td></tr>
    <tr><td>Optimizer</td><td>AdamW</td></tr>
    <tr><td>Peak learning rate</td><td>3 × 10⁻³</td></tr>
    <tr><td>Weight decay</td><td>0.1</td></tr>
    <tr><td>Batch size (sequences)</td><td>64</td></tr>
    <tr><td>Optimizer steps</td><td>9,375</td></tr>
    <tr><td>Schedule</td><td>WSD</td></tr>
    <tr><td>Warmup</td><td>Linear from 0, first 1% of steps</td></tr>
    <tr><td>Decay</td><td>Linear to 0</td></tr>
    <tr><td>Final validation loss</td><td>2.925</td></tr>
  </tbody>
</table>
<p class="table-caption"><b>Table 1.</b> Hyperparameters for the default recipe</p>

## Single hyperparameter sweeps

Let's first investigate the effect of sweeping individual hyperparameters that seem to matter the most.
We do this for: LR, WD, warmup, and batch size. We space out the HP intervals by
a factor of 3 for all except batch size, which uses 2.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_sweeps_train_val.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Four panels of final training and validation loss against learning rate, weight decay, warmup fraction and batch size, on a shared vertical axis."
    caption="Final training and validation loss for each sweep, on a shared vertical axis. Learning rate moves the loss the most."
%}

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_sweep_curves_train_val.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Four panels of training and validation loss over training tokens, two lines per run, for the learning rate, weight decay, warmup and batch size sweeps."
    caption="Training and validation loss during training for the same runs."
%}

Observations:
1. LR is by far the most sensitive HP to tune
2. WD is relatively flat, but still has some curvature
3. Too little warmup hurts the model, likely because 
4. Larger batch sizes hurt, likely due to fewer optimizer steps being taken
5. Since we only ever see each token once (single-epoch training), train and val loss mostly follow the same trends,
and we can just show val loss for subsequent single-epoch runs

## Tuning two hyperparameters together

The choice of hyperparameters to be tuned are chosen based on theory of how they
woudl likely interact with each other.

### Batch size and learning rate

Since we keep the total number of tokens seen fixed, a larger batch means that
the gradient contributions from batch elements are averaged with less variance,
but also implies that we will take fewer optimizer steps, which decreases the effective
update size on the weights over training. 

So it is a natural guess that learning rate should
increase with respect to batch size, though the question is by how much.
I tried increasing LR by both sqrt and linearly with respect to batch size,
and explored both increasing and decreasing the batch size by 4x.

The results are surprising:

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair1_bs_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Final validation loss against learning rate for batch sizes 16, 64 and 256."
    caption="Final validation loss against learning rate at three batch sizes. The dashed line gives batch size 256 the same 93 warmup steps as batch size 64."
%}

As batch size was increased from 64 to 256, and LR increased from 2x to 4x, validation loss only increased. I then tried to decrease LR by 2x, and validation loss also increased.

For the other direction, as batch size was decreased from 64 to 16, validation loss improved slightly when decreased by 2x but increased for 4x. 

The lack of a clear trend here suggests that there may be other confounders. In
particular, the large spike in final validation loss at batch size 256 was very
asymmetric from the batch size 16 case. As the batch size was quadrupled, our
number of optimizer steps dropped 4x, and similarly number of warmup steps also
fell 4x. We did see in the previous section how too little warmup can hurt, 
which can explain the asymmetry between increasing vs decreasing batch size (and
inversely number of warmup steps) in this case.

The original number of warmup steps was 93. At BS 256, this became 23. I did
another two runs to increase warmup fraction to 4%, which restores this to 93 steps. 
This is shown in the dotted plot, which improves from BS256 (but does not
recover the performance at BS64).

### Batch size and warmup

Given our previous findings, looking at batch size and warmup seems important.

First, some intuition for why warmup is important: in the initial updates,
Adam's running first and second moment estimates are very noisy, and in
addition, the loss landscape at initialization has high curvature and taking
large steps is unstable. These both require a number of steps to settle.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair2_bs_warmup.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=4
    alt="Final validation loss against warmup steps for batch sizes 32, 64, 128 and 256."
    caption="Final validation loss against warmup steps at four batch sizes. Batch size 256 improves when it gets as many warmup steps as batch size 64."
%}

We see that increasing warmup steps helps, but at the larger batch sizes still doesn't
recover the performance at BS64, since in both cases they take fewer optimizer
steps. 

### Warmup and learning rate

Depending on the stage of training, there is a ceiling on the learning rate where the model can train,
which starts small at initialization. This ceiling gradually increases as Adam statistics stabilize,
and the model weights moves to a landscape with less curvature. Therefore, the amount of warmup
depends on the peak learning rate, and one can imagine that the slope of LR over steps cannot be too large.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair3_warmup_lr.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Runs at four learning rates. The left panel plots final validation loss against warmup steps. The right panel plots each run's loss minus the loss of the longest-warmup run at the same learning rate, against peak learning rate divided by warmup steps."
    caption="Left: final validation loss against warmup steps at four learning rates. Right: each run's loss minus the loss of the longest-warmup run at the same learning rate, against the ramp slope, peak learning rate divided by warmup steps."
%}

The left plot shows that as learning rate increases, more warmup steps helps, up to a certain point. It doesn't help
at all for the smallest LR, and plateaus for 0.003, but continues to help for the other two that are larger.

The x-axis on the right plot gives the slope of the increase in LR over steps. 
It tells us that slope can be safely increased up until 3e-5, after which it begins to hurt.
It was also interesting that it appears to hurt at a similar slope between the different peak LRs.


### Learning rate and weight decay

Learning rate and weight decay interact by changing the effective step size of each update.
We can see this in the update of AdamW:
$$w \leftarrow w - \text{LR} \cdot \text{(Adam update)} - \text{LR} \cdot \text{WD} \cdot w$$

In particular, we see 

**Keep learning rate $\times$ weight decay fixed when you change the learning
rate.** The best product was $9 \times 10^{-4}$ at learning rates
$1 \times 10^{-3}$, $3 \times 10^{-3}$ and $9 \times 10^{-3}$. This was only
shown at batch size 64. Across batch sizes, use the rule in the next section.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair4_lr_wd.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Final validation loss at three learning rates against weight decay on the left, and on the right each run's loss above the best run at the same learning rate against learning rate times weight decay."
    caption="Left: final validation loss against weight decay at three learning rates. Right: each run's loss above the best run at the same learning rate, against learning rate $\times$ weight decay. Each learning rate has its lowest loss at the same product."
%}

### Batch size and weight decay

**A larger batch wants more weight decay.** Each step shrinks the weights by a
fraction learning rate $\times$ weight decay, so the total shrinkage over a run
scales with learning rate $\times$ weight decay $\times$ steps. Batch size 256
takes $4\times$ fewer steps, so at the same settings it gets $4\times$ less
total decay.

The candidate rule is to keep learning rate $\times$ weight decay $\times$ steps
fixed. At the best batch size 64 run, which used weight decay 0.3, it is
$0.003 \times 0.3 \times 9375 \approx 8.4$. For batch size 256, with a quarter
of the steps, that predicts a best weight decay of about $1.2$.

This fits the runs but is not confirmed. Batch size 256 improved from 3.020 to
2.991 to 2.973 as weight decay went from 0.1 to 0.3 to 0.9, and the loss was
still falling at 0.9. One run above 0.9 would show whether it turns up near 1.2.

The learning rate and weight decay rule above is the special case where the
step count does not change.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair5_bs_wd.webp"
    class="z-depth-1"
    zoomable=true
    num=7
    alt="Final validation loss for batch sizes 64 and 256 against weight decay on the left, and on the right each run's loss above the best run at the same batch size against peak learning rate times weight decay times optimizer steps."
    caption="Left: final validation loss against weight decay at two batch sizes. Right: each run's loss above the best run at the same batch size, against learning rate $\times$ weight decay $\times$ steps. Batch size 256 is still improving at weight decay 0.9."
%}

### The pattern across all five

Changing the batch size at a fixed token budget changes the step count. That
silently changes the number of warmup steps and the total weight decay. Most of
the apparent penalty for batch size 256 came from those two side effects.

## Learning rate schedules

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_schedules.webp"
    class="z-depth-1"
    zoomable=true
    num=8
    alt="Top panel: validation loss over training tokens, one line per learning rate schedule. Bottom panel: the learning rate each schedule used over the same tokens."
    caption="Top: validation loss during training under each learning rate schedule. Bottom: the learning rate each schedule used. Solid lines use a peak learning rate of $3 \times 10^{-3}$. Dashed lines lower the peak so that the average learning rate matches linear decay's."
%}

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_decay_fraction.webp"
    class="z-depth-1"
    zoomable=true
    num=9
    alt="Left panel: final validation loss against the fraction of the run spent decaying the learning rate. Right panel: validation loss over training tokens for the same runs."
    caption="Left: final validation loss against the fraction of the run spent decaying the learning rate. Right: validation loss during training for the same runs."
%}

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_sched_rounds.webp"
    class="z-depth-1"
    zoomable=true
    num=10
    alt="Three panels of final validation loss by schedule, against warmup steps, weight decay and peak learning rate."
    caption="Final validation loss by schedule. Left: against warmup steps, at learning rate $9 \times 10^{-3}$ and weight decay 1.0. Middle: against weight decay, at learning rate $3 \times 10^{-3}$. Right: against peak learning rate, at weight decay 0.1."
%}
