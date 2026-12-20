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

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1b_predicted_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Optimal learning rate against training tokens on log axes, with diamonds at the three smallest budgets, the power law fitted to them, dashed beyond them, and labeled squares on the dashed part at 1.23B, 1.84B and 2.46B tokens."
    caption="The power law from the previous figure extended to 1.2288B, 1.8432B and 2.4576B training tokens, on log axes. It is fitted to the three smallest budgets only (diamonds), solid over those budgets and dashed where it is extrapolated. The squares are the learning rates it predicts at the larger budgets. No run at those budgets is used."
%}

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

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1ab_val_curves.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=6
    alt="Six panels of validation loss against training tokens so far, one panel per training budget from 154M to 2.46B tokens, each with one line for each peak learning rate of 0.0015, 0.003 and 0.006."
    caption="Validation loss over the whole run for the 18 AdamW runs, with one panel per training budget and one shade per peak learning rate. All panels share one log loss axis, and each has its own token axis. Where lines overlap, the higher learning rate is drawn on top."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_transfer/p1c_two_laws.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=7
    alt="Fitted optimal learning rate against training tokens on log axes, with six diamonds and two power laws, one fitted to all six budgets and one to the three largest, each extended to a square at 4.92B tokens."
    caption="Two power laws for the AdamW optimal learning rate, one fitted to all six budgets and one to the three largest. Each is solid over the budgets it was fitted to and dashed where it is extrapolated. The squares are the learning rates they predict at 4.9152B tokens, where no run has been trained."
%}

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
