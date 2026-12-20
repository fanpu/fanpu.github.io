---
title: "Hyperparameter Tuning on Small Transformer Models"
layout: distill
tags: [machine-learning]
cover: sognefjord_low_cloud.webp
cover_preview: sognefjord_low_cloud_preview.webp
caption: Sognefjord, Vestland, Norway
class: post-template
author: fanpu
giscus_comments: true
description: "Theoretical intuition and empirical results on how to think about hyperparameter tuning."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

## Hyperparameter Tuning with Educated Priors

At the scale of today's expensive training runs, one can no longer rely on
classical hyperparameter tuning techniques like grid search or bayesian
optimization to choose optimal hyperparameters. This post explores the importance
of various hyperparameters and how they interact with each other.

In this post, we will explore how:
- Learning rate is by far the most important knob to tune
- Weight decay is not very sensitive for schedulers with decay
- Too little warmup steps hurts a lot. The amount of warmup steps required depends on the peak LR, as steep LR ramp-up hurts
- Large batches degrade fixed-token runs (due to fewer optimizer steps)
- Learning rate decay helps significantly. The specific shape of decay (linear, cosine) does not matter as much as having any decay at all
- Hold peak LR x weight decay x optimizer steps constant after tuning
- Weight decay can transfer between LR schedules that have decay
- Adam $\beta_1$ is not very sensitive for values with reasonable EMA memory length (0.8-0.95)
- Adam $\beta_2$ does not matter as much with sufficient warmup steps

## Setup

The context and architecture is largely driven from [Stanford CS 312: Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).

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
3. Too little warmup hurts the model
4. Larger batch sizes hurt, likely due to fewer optimizer steps being taken
5. Since we only ever see each token once (single-epoch training), train and val loss mostly follow the same trends,
and we can just show val loss for subsequent single-epoch runs

## Tuning two hyperparameters together

The choice of hyperparameters to be tuned are chosen based on theory of how they
would likely interact with each other.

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
This is shown in the dashed plot, which improves from BS256 (but does not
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

Learning rate and weight decay interact by changing the memory length of each AdamW update.

In particular, given the AdamW update with learning rate $\eta$, weight decay
$\lambda$ and Adam's normalized step $u_t$,

$$
w_t = (1 - \eta \lambda) w_{t-1} - \eta u_t.
$$

If our network is scale-invariant in the weights (i.e presence of normalization layers), then
the scaling of $u_t$ by $\eta$ does not matter. In addition, Adam is also scale-invariant in gradients,
since the updates normalize gradients by their second moment.

This means that the part that does matter is just the first term, where the weights forget old updates at rate
$\eta \lambda$ per step.
See my [previous blog post](/blog/2026/adamw-weights-are-an-ema-of-optimizer-updates/) for more details.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair4_lr_wd.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=6
    alt="Final validation loss against weight decay at learning rates 0.001, 0.003 and 0.009, with each line's lowest point ringed, at weight decay 0.9, 0.3 and 0.1."
    caption="Final validation loss against weight decay at three learning rates, shaded light to dark, all at batch size 64. Each line's lowest point is ringed and labeled with its weight decay. The star and the gray line mark the default run (learning rate $3 \times 10^{-3}$, weight decay 0.1)."
%}

In the plot above, we can see that keeping LR * WD at around 9e-4 is optimal.

### Batch size and weight decay

As we increase our batch size, we take fewer optimizer steps, and therefore the 
effective amount by which we shrink our weights decreases. This might suggest that we should 
increase weight decay.

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_pair5_bs_wd.webp"
    class="z-depth-1"
    zoomable=true
    num=7
    alt="Left: final validation loss against weight decay for batch sizes 16, 64 and 256, with each line's lowest point ringed, at weight decay 0.1, 0.3 and 0.9. Right: weight decay against batch size on log axes, with every weight decay tried at each batch size as an open circle and the best one as a filled dot, labeled 0.1, 0.3 and 0.9, a dashed line of weight decay proportional to batch size through batch size 64, and a solid line fitted through the three filled dots, weight decay proportional to batch size to the power 0.79."
    caption="All runs use learning rate $3 \times 10^{-3}$. Left: final validation loss against weight decay at batch sizes 16, 64 and 256, shaded light to dark. Batch size 256 uses 93 warmup steps, as batch size 64 does, and batch size 16 uses 375. Each line's lowest point is ringed and labeled with its weight decay, and the star marks the default run. Right: weight decay against batch size, both axes log scale. Open circles are the weight decays tried at each batch size, and the filled dot is the one with the lowest final validation loss, so the best value is known only to the spacing of the values tried. The dashed line has slope 1 through batch size 64, weight decay = 0.3 $\times$ batch size / 64, which keeps learning rate $\times$ weight decay $\times$ optimizer steps fixed at this learning rate and token budget. The solid line is a least-squares power law through the three filled dots, with exponent 0.79. The filled dots can only sit on weight decays that were tried, so the fitted exponent is known only to the spacing of that grid."
%}

The above plot shows that as we increase batch size, we should scale weight decay roughly linearly. 
A power law fit gave a scaling rule of weight decay $\propto$ (batch size)$^{0.79}$, though it's probably overfitty given how few samples we have.

### Peak LR $\times$ weight decay $\times$ optimizer steps

In my [previous blogpost](/blog/2026/adamw-weights-are-an-ema-of-optimizer-updates/), we saw how AdamW weights behaves as an EMA of updates
with a timescale of $1/\eta \lambda$. This means it takes
$1/\eta\lambda$ steps for the contribution of an update to be decayed to $1/e$
of its initial value. Then a possible intuition is that we want to keep the number
of effective "EMA windows" fixed: if $\eta\lambda$ is larger, then the windows
are smaller and we need fewer steps, and vice versa. This is the idea from the paper
[How to set AdamW's weight decay as you scale model and dataset size](https://arxiv.org/abs/2405.13698).

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_lr_wd_steps.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=8
    alt="Each run's loss above the best run on its own line, against peak learning rate times weight decay times optimizer steps, for five weight decay sweeps: learning rates 0.001, 0.003 and 0.009 at batch size 64 in shades of blue, and learning rate 0.003 at batch sizes 16 and 256 in shades of orange. Each line is labeled with its learning rate and batch size."
    caption="Each run's final validation loss above the best run on its own line, against peak learning rate $\times$ weight decay $\times$ optimizer steps (log scale), where optimizer steps are 600,000 ÷ batch size. Each line sweeps weight decay at the learning rate and batch size in its label. The blue lines are learning rates 0.001, 0.003 and 0.009 at batch size 64, from the learning rate and weight decay figure. The orange lines are batch sizes 16 and 256 at learning rate 0.003, from the batch size and weight decay figure; the batch size 256 runs use 93 warmup steps (4% of their 2344 steps). The learning rate 0.003, batch size 64 sweep belongs to both groups, so it is drawn once. From 8.4 to 25.3 the learning rate 0.009 line runs under it and is drawn wider so it shows. The numbers under the zero line are the x positions of the lines' lowest points. Where lines share a point, their dots are nested so each color shows; dot size carries no other meaning."
%}

In the plot above, each line has LR and batch size fixed, and sweeps across weight decay. The results show that the minima roughly coincide within a factor of 1.8, which lends support to this rule.

## Co-varying all hyperparameters

### Learning rate scheduler

Let's see the impact of changing our LR scheduler. Recall we use 1% warmup by default. 
We try a few different flavors: 

- Constant, with no warmup
- Constant (with warmup, equivalent to WSD 0.0)
- WSD 0.1 (decay last 10%)
- Linear
- Cosine

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_schedules.webp"
    class="z-depth-1"
    zoomable=true
    num=9
    alt="Two stacked panels for five learning rate schedules with the same peak learning rate, 0.003. Top: validation loss over training tokens, each line labeled with its schedule and final loss. Bottom: the learning rate each schedule used over the same tokens, with an inset of the first 300 steps showing the warmup."
    caption="Five schedules with the same peak learning rate, $3 \times 10^{-3}$. Top: validation loss during training, with each run's final loss beside its name. Bottom: the learning rate each run used. The inset zooms in on the first 300 steps, where the 93-step warmup takes place."
%}

On the top plot, we see that decay of any form is really important to reduce final val loss, and that
the method of decay doesn't matter as much as whether decay happens at all.

One confounder here is that the "average" learning rate is different between the schedules, so we also account for that
by decreasing the LR for constant by halving its peak:

<table class="data-table">
  <thead>
    <tr><th>Schedule</th><th>Peak LR</th><th>Average LR</th><th>Final validation loss</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="4"><b>Same peak LR</b></td></tr>
    <tr><td>Linear (default)</td><td>0.003</td><td>0.00150</td><td>2.925</td></tr>
    <tr><td>Cosine</td><td>0.003</td><td>0.00150</td><td>2.933</td></tr>
    <tr><td>WSD 0.1</td><td>0.003</td><td>0.00284</td><td>2.956</td></tr>
    <tr><td>Constant (with warmup, WSD 0.0)</td><td>0.003</td><td>0.00298</td><td>3.101</td></tr>
    <tr><td>Constant, with no warmup</td><td>0.003</td><td>0.00300</td><td>3.170</td></tr>
    <tr><td colspan="4"><b>Same average LR as linear decay</b></td></tr>
    <tr><td>WSD 0.1</td><td>0.00158</td><td>0.00149</td><td>2.949</td></tr>
    <tr><td>Constant (with warmup, WSD 0.0)</td><td>0.0015</td><td>0.00149</td><td>3.058</td></tr>
  </tbody>
</table>
<p class="table-caption"><b>Table 2.</b> Peak and average learning rate of each schedule run. The average is taken over all 9,375 steps, warmup included. Linear and cosine decay from a peak of 0.003 average 0.0015, and the last two runs lower the peak of the flatter schedules until their average matches it.</p>

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_schedules_avg_lr.webp"
    class="z-depth-1"
    zoomable=true
    num=10
    alt="Two stacked panels for four learning rate schedules with the same average learning rate, 0.0015. Top: validation loss over training tokens, each line labeled with its schedule and final loss. Bottom: the learning rate each schedule used over the same tokens, with an inset of the first 300 steps showing the warmup."
    caption="Four schedules with the same average learning rate, $1.5 \times 10^{-3}$. Linear and cosine decay reach it from a peak of $3 \times 10^{-3}$, and the other two schedules reach it with a lower peak. Top: validation loss during training, with each run's final loss beside its name. Bottom: the learning rate each run used. The inset zooms in on the first 300 steps, where the 93-step warmup takes place."
%}

Here, we conclude that decaying is still extremely important as matching the
average LR did not help to improve constant LR.

### Decay fraction for WSD LR scheduler

What is the right amount to decay? We run this for the following decay fraction for WSD: 0% (i.e no decay), 10%, 20%, 50%, 100% (i.e linear):

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_decay_fraction.webp"
    class="z-depth-1"
    zoomable=true
    num=11
    alt="Left panel: final validation loss against the fraction of the run spent decaying the learning rate (0, 0.1, 0.2, 0.5 and 1), each point labeled with its loss, the default run at 1 marked with a star and a gray line at its loss. Right panel: validation loss over training tokens for the same five runs, each line labeled with its fraction and shaded from light (0) to dark (1), with a shade key beside the panel."
    caption="Left: final validation loss against the fraction of the run spent decaying the learning rate, with each point's loss written beside it. The star is the default run, which decays over the whole run, and the gray line marks its loss. Right: validation loss during training for the same runs. Each line is labeled with its decay fraction, and its shade matches its point on the left. The key beside the panel shows the shade direction: lighter lines decay over less of the run."
%}

From this experiment, it looks like having any decay at all helps a lot. 50% comes close to 100%, so it seems it's not very sensitive when decay fraction is sufficiently large (i.e >20%).

### Does best weight decay depend on choice of scheduler?

If we tune WD for a particular LR scheduler and then change the scheduler, does 
the optimal WD value change?

To answer this, I sweep WD against different choices of LR scheduler:

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_sched_rounds.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=12
    alt="Final validation loss against weight decay at learning rate 0.003, with one line each for a constant learning rate after warmup, linear decay and cosine decay. Linear and cosine overlap at this scale, and an inset zooms in on the two. Each line's lowest point is ringed and labeled with its weight decay: 0.0333 for the constant learning rate, 0.3 for linear and cosine. A star marks the default run."
    caption="Final validation loss against weight decay (0.0333, 0.1, 0.3 and 0.9, log scale) at learning rate $3 \times 10^{-3}$, for a learning rate held constant after warmup, for linear decay and for cosine decay. The inset zooms in on linear and cosine, which overlap in the main panel. Each line's lowest point is ringed and labeled with its weight decay. Linear and cosine share their lowest point at 0.3, so one label in the inset serves both rings. The star and the gray line mark the default run (linear decay, weight decay 0.1), not the best one."
%}

We see that there is possible weight decay transfer between the schedulers that
have decay (i.e between cosine and linear), but not between those that don't
have decay. This aligns with earlier observations of final loss of schedulers with any
form of decay being similar.

### Adam's momentum

Adam's $\beta_1$ controls the momentum of Adam's gradients:
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$

This helps with smoothing out gradient noise that comes from sampling batches. 
A higher $\beta_1$ smooth over more batches, which is helpful
when there is a lot of gradient noise, but also suffers from containing staler gradients. 

This gives us the following intuition:
1. When gradient noise is large, higher $\beta_1$ helps
2. When the loss surface changes quickly (i.e has high curvature or learning rate is high) across updates, gradients would go stale faster, and lower $\beta_1$ helps

Our DCLM dataset is a quality-filtered subset of Common Crawl, so we might
expect there to only be moderate noise. The default AdamW $\beta_1$ is 0.9. At
$\beta_1=0$ (i.e no momentum), we expect it to perform poorly since we know
there is noise and momentum is used in all popular optimizers. $\beta_1=0.99$ is
also likely a poor choice, since the memory of each gradient is increased 10x
from 0.9 to 0.99.

Let's see the results for $\beta_1=0,0.5,0.8,0.9,0.95,0.99$:

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p5a_beta1_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=13
    alt="Four panels of loss against optimizer step for Adam beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99. The top row is validation loss and the bottom row is training loss. The left column shows the whole run, where the 0.99 line spikes several times and ends at a validation loss of 5.17 while the other five end between 2.93 and 3.01. The right column starts at step 2,000 and zooms in on those five, with an inset of the last steps for 0.8, 0.9 and 0.95."
    caption="Validation loss (top) and training loss (bottom) during training, one line per Adam $\beta_1$, shaded light (0) to dark (0.99). Left: the whole run, with steps on a log scale. Right: from step 2,000, zoomed in on the five values other than 0.99, which is above this range. The insets zoom in on the last steps of 0.8, 0.9 and 0.95, which nearly overlap. Training loss is averaged over the 94 steps between two validation evals. All runs use the default settings apart from $\beta_1$, with one seed each, and 0.9 is the default."
%}

I was surprised that the $\beta_1=0.99$ run crashed out, whereas $\beta_1=0$ trained. 
We can better understand the influence of $\beta_1$ by its EMA memory:

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/ema_timescales.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=14
    alt="Weight of a past gradient in Adam's momentum, relative to the newest gradient, against its age from 0 to 30 steps, one line each for beta1 0, 0.5, 0.8, 0.9, 0.95 and 0.99, labeled with memories of 1, 2, 5, 10, 20 and 100 steps. The lines for 0 to 0.8 fall close to zero within about 20 steps, while 0.99 is still at 74% after 30 steps."
    caption="How much a past gradient counts in the momentum relative to the newest one, $\beta_1^k$ for a gradient from $k$ steps ago, one line per $\beta_1$, shaded light (0) to dark (0.99). Under each $\beta_1$ is its memory, $1/(1-\beta_1)$ steps, roughly how many recent batches the momentum averages over. Calculated from the momentum formula, not measured in a run."
%}

From this perspective, 5-20 steps of memory (corresponding to $\beta_1=0.8-0.95$) all land pretty close together,
whereas too few steps (1-2) or too many (100) trains poorly.

### Does smaller Adam $\beta_2$ require less warmup?

$\beta_2$ sets the duration of Adam's memory of gradient sizes. 
Since the network is randomly initialized, the gradient sizes can change quickly
at the start. The hypothesis is that with a smaller $\beta_2$, it forgets the gradient scale from the initial
chaotic steps faster, so the second moment estimates converge faster and allow us to get away with less warmup.

I put this intuition to test by trying $\beta_2 = 0.9,0.95,0.99$:

{% include figure.liquid
    path="/assets/img/posts/hp_tuning/p1_beta2_warmup.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=15
    alt="Final validation loss against warmup steps (10, 31, 93 and 281), one line each for Adam beta2 0.9, 0.95 and 0.99."
    caption="Final validation loss against warmup steps, one line per Adam $\beta_2$ (0.9, 0.95 and 0.99), shaded light to dark. Only $\beta_2 = 0.95$ has a 93-step run. All runs use learning rate $3 \times 10^{-3}$, batch size 64, weight decay 0.1 and linear decay. The star is the default, $\beta_2 = 0.95$ with 93 warmup steps."
%}

The results above do not support this hypothesis. On the contrary, it shows that when there are few warmup steps (10), having a higher $\beta_2$ helps, and it does not seem to matter as much at 31 or 281 warmup steps.

## Conclusions

Even on these small models, we can see trends on what hyperparameters are important to tune, and what 
should be considered when tuning things jointly.

The broad themes and gotchas to take note are:
- Under a fixed token budget, changing batch size also changes number of optimizer steps, which influences number of warmup steps and number of AdamW EMA update windows
- Always ensure your run goes through learning rate decay when comparing results (which caused the initial discrepancies in the Kaplan vs Chinchilla scaling laws), as we saw how important it is!
- Slope of LR ramp up (based on peak LR and warmup steps) is important
- Keeping LR x weight decay x optimizer steps fixed could be a good rule of thumb (this does not seem to be common wisdom/knowledge)