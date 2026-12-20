---
title: "Optimal Learning Rate Transfer"
published: false
layout: distill
tags: [machine-learning]
cover: lake_wakatipu_sunset_pink.webp
cover_preview: lake_wakatipu_sunset_pink_preview.webp
caption: Lake Wakatipu, Otago, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

Sweeping the learning rate is expensive at full scale, because every point in the sweep
costs a full training run. It would be much cheaper to tune it on short runs and carry the answer over to
the long one. That only works if we know how the optimal learning rate changes as we train
on more data.

It is not obvious what the answer should be. The model is the same, so maybe the optimal
learning rate stays the same too. But convergence theorems from convex optimization suggest that it should
shrink as $1/\sqrt{T}$ or $1/T$, where $T$ is the number of training steps. Papers that measured it for
language models don't agree on a scaling rule either
([Li et al., 2025](https://arxiv.org/abs/2503.04715) compare several).

In this post, we keep the model fixed and only increase the number of training tokens. We
fit a rule for the optimal learning rate on small token budgets, use it to predict the larger ones, and then
check whether a different optimizer makes the optimal learning rate easier to predict.

## Setup

We use the same d8 model (8 layers, width 512) as the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), trained with AdamW
at weight decay 0.1. The learning rate warms up over the first 1% of steps to its peak
value $\eta$, then decays linearly to zero. We only change $\eta$ and the number of training tokens $D$.

The batch size is fixed at 64 sequences of 1024 tokens, so twice the tokens means twice the steps.
The smallest budget of 153.6M tokens is 2,344 steps, and the largest of 2.4576B is 37,500.

We find the rule in two steps:

1. **Within a budget**, we fit a quadratic to the final validation loss as a function of
   $\log \eta$. The minimum of the curve is our estimate of the optimal learning rate $\eta^*$ for
   that budget.
2. **Across budgets**, we fit a power law $\eta^* \propto D^{\gamma}$. If $\gamma = 0$, the optimal
   learning rate doesn't depend on the budget. If $\gamma = -0.5$, it follows the $1/\sqrt{T}$ rule.

The runs at these budgets were provided by Stanford's CS 312, the course this is an assignment for, with one seed per run.

## What Do Small Budgets Tell Us?

We start with the three cheapest budgets, 153.6M, 307.2M and 614.4M tokens, with three peak learning
rates at each.

My guess was that more tokens would favor a lower learning rate. A longer run
has more gradient steps, so it can afford to take smaller ones, and smaller steps should
mean fewer loss spikes. For the size of the effect, I guessed $\gamma$ around $-0.5$.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1a_loss_vs_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Final validation loss against peak learning rate on a log axis, with one line of three dots for each training budget of 154M, 307M and 614M tokens, and a diamond at the minimum of each fitted line."
    caption="Final validation loss against peak learning rate for AdamW at 153.6M, 307.2M and 614.4M training tokens. Each dot is one run. Each line is a quadratic in log learning rate (three points, exact fit, so it gives no error estimate), and the diamond is its minimum."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1a_optimal_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=2
    alt="Fitted optimal learning rate against training tokens on log axes, with three diamonds, one per budget, and a straight line fitted to them."
    caption="Fitted optimal learning rate against training tokens for AdamW at the three smallest budgets, on log axes. Each diamond is the minimum of one quadratic from the previous figure. The line is a power law fitted by least squares in log learning rate and log tokens, with its exponent written beside it."
%}

## Does the Rule Hold at Larger Budgets?

A power law has two parameters, so fitting three points well doesn't say much. The rule is only useful if
it can predict budgets that it has not seen. We extend it to
1.2288B, 1.8432B and 2.4576B tokens, which gives a predicted optimal learning rate for each one.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1b_predicted_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Optimal learning rate against training tokens on log axes, with diamonds at the three smallest budgets, the power law fitted to them, dashed beyond them, and labeled squares on the dashed part at 1.23B, 1.84B and 2.46B tokens."
    caption="The power law from the previous figure extended to 1.2288B, 1.8432B and 2.4576B training tokens, on log axes. It is fitted to the three smallest budgets only (diamonds), solid over those budgets and dashed where it is extrapolated. The squares are the learning rates it predicts at the larger budgets. No run at those budgets is used."
%}

To check these predictions, we fit the runs at the three larger budgets in the same way as before.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1b_loss_vs_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=4
    alt="Final validation loss against peak learning rate on a log axis, with one line of three dots for each training budget of 1.23B, 1.84B and 2.46B tokens, and a diamond at the minimum of each fitted line."
    caption="Final validation loss against peak learning rate for AdamW at 1.2288B, 1.8432B and 2.4576B training tokens, drawn like the first figure but with its own loss axis and its own shades. Each line is a quadratic in log learning rate (three points, exact fit, so it gives no error estimate)."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1b_optimal_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=5
    alt="Fitted optimal learning rate against training tokens on log axes, with six diamonds, one per budget, and the power law fitted to the three smallest budgets, dashed beyond them."
    caption="Fitted optimal learning rate against training tokens for AdamW at all six budgets, on log axes. The power law is fitted to the three smallest budgets only (filled diamonds). It is solid over those budgets and dashed where it is extrapolated. Open diamonds are the optima fitted at the three larger budgets."
%}

The final loss tells us which learning rate won, but not how it got there. A learning rate
could be behind for most of the run and only catch up as it decays, so we
also look at the validation loss over the whole run.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1ab_val_curves.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=6
    alt="Six panels of validation loss against training tokens so far, one panel per training budget from 154M to 2.46B tokens, each with one line for each peak learning rate of 0.0015, 0.003 and 0.006."
    caption="Validation loss over the whole run for the 18 AdamW runs, with one panel per training budget and one shade per peak learning rate. All panels share one log loss axis, and each has its own token axis. Where lines overlap, the higher learning rate is drawn on top."
%}

## Which Budgets Should We Fit?

Suppose we now want to train on 4.9152B tokens, twice our largest budget. We have six budgets to
fit a power law to, but it is not clear that we should use all of them:

- **All six budgets** give more points, so the noise in any one of them matters less. But this assumes that
  one power law holds over the whole range. If it doesn't, the small budgets pull the
  fit away from where we want to predict.
- **The three largest budgets** are closest to the target. But with only three points, an error
  in one of them can change the slope a lot, and the error grows as we extrapolate.

This is a bias-variance tradeoff. To test it, we can train at both predicted learning
rates and see which one gets the lower loss.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1c_two_laws.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=7
    alt="Fitted optimal learning rate against training tokens on log axes, with six diamonds and two power laws, one fitted to all six budgets and one to the three largest, each extended to a square at 4.92B tokens."
    caption="Two power laws for the AdamW optimal learning rate, one fitted to all six budgets and one to the three largest. Each is solid over the budgets it was fitted to and dashed where it is extrapolated. The squares are the learning rates they predict at 4.9152B tokens, where no run has been trained."
%}

## Is Hyperball More Predictable?

How much a step changes a weight matrix depends on the size of the update relative to the size of the weights.
With AdamW, the weight norm changes during training, in a way that depends on the learning
rate, the weight decay and the number of steps. So the same learning rate can mean a different relative
change at a different budget, which could make the optimal learning rate harder to predict.

Hyperball removes this effect by keeping the norm of each weight matrix fixed. For a weight matrix $W_t$ with Adam update
direction $U_t$, it takes a step whose size is set relative to the weight norm, and then
rescales the result back to the original norm:

$$
\widetilde{W}_{t+1} = W_t - \eta_t \lVert W_t \rVert_F \frac{U_t}{\lVert U_t \rVert_F},
\qquad
W_{t+1} = \frac{\lVert W_t \rVert_F}{\lVert \widetilde{W}_{t+1} \rVert_F} \widetilde{W}_{t+1}
$$

Here $\eta_t$ is the learning rate at step $t$, and $\lVert \cdot \rVert_F$ is the Frobenius norm. Before the rescaling, each
step moves the matrix by exactly a fraction $\eta_t$ of its norm, whatever the budget. Since the norm can't grow, there
is no weight decay. Embeddings, normalization parameters and biases still use regular Adam, with a
learning rate of about $0.104\eta_t$, the ratio used in the provided runs.

If the changing weight norm makes the optimal learning rate for AdamW less predictable, then the optimal learning
rate for Hyperball should stay closer to a single power law. We test this on the same three small budgets, with eight
learning rates at each.

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1d_hyperball_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=8
    alt="Two panels of final validation loss against peak learning rate on a log axis for Hyperball at 154M, 307M and 614M tokens. Left: all eight learning rates. Right: the four learning rates in the fit, with a fitted line and a diamond at its minimum for each budget."
    caption="Final validation loss against peak learning rate for Hyperball at 153.6M, 307.2M and 614.4M training tokens, with eight runs per budget. Each line is a least-squares quadratic in log learning rate, fitted to the four runs from 0.006 to 0.03 (filled dots). The runs at 0.003 and below (open dots) are left out of the fit. Left: every run. Right: only the runs in the fit, on a narrower loss axis."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1d_optimal_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=9
    alt="Two panels of fitted optimal learning rate against training tokens on log axes, AdamW on the left and Hyperball on the right, each with three diamonds and a fitted power law."
    caption="Fitted optimal learning rate against training tokens for AdamW (left) and Hyperball (right) at the same three budgets, each with its own power law. The two learning rates are different quantities, so each panel has its own axis. Both axes cover the same ratio from bottom to top, so the slopes can be compared but the heights cannot."
%}
