---
title: "Scaling Learning Rate and Weight Decay Together"
published: false
layout: distill
tags: [machine-learning]
cover: central_otago_grassland.webp
cover_preview: central_otago_grassland_preview.webp
caption: Central Otago, New Zealand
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
    path="/assets/img/posts/lr_wd_scaling/p2a_contours.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=1
    alt="Four contour panels of fitted final validation loss over peak learning rate and weight decay on log axes, one each for 154M, 307M, 614M and 1.23B training tokens, with nine runs marked by dots and their measured loss, a diamond at the fitted minimum, and a dashed line through it where learning rate times weight decay is constant."
    caption="Final validation loss over peak learning rate and weight decay for AdamW at four training budgets. Each dot is one run (one seed) with its measured loss beside it. The contours are a quadratic in log learning rate and log weight decay, with a cross term, fitted by least squares to the nine runs in the panel. They show fitted loss above that panel's fitted minimum, which is marked by the diamond, and use the same levels in every panel. Each level is double the one before. Along the dashed line, learning rate times weight decay equals its value at the diamond. Each panel has its own axis ranges."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_wd_scaling/p2a_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Two panels against training tokens on log axes. Left: fitted optimal learning rate at four budgets with weight decay tuned and with weight decay fixed at 0.1, each with a power law. Right: fitted optimal weight decay at the same budgets with a power law."
    caption="Fitted optimal learning rate (left) and weight decay (right) against training tokens for AdamW, on log axes. With weight decay tuned, each diamond is the minimum of one quadratic from the previous figure. With weight decay fixed at 0.1, each is the minimum of a quadratic in log learning rate through three runs. Each line is a power law fitted by least squares to its four diamonds, and its R² is computed in log-log space. There is one seed per run."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_wd_scaling/p2a_joint_vs_fixed.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=3
    alt="Two panels against training tokens on a log axis. Left: lowest final validation loss at four budgets with weight decay fixed at 0.1 and with weight decay tuned. Right: the difference between the two at each budget, labeled 0.0447, 0.0281, 0.0078 and 0.0017."
    caption="Left: the lowest measured final validation loss at each budget, from three learning rates with weight decay fixed at 0.1 and from the nine combinations of learning rate and weight decay. At 1.23B tokens the two dots nearly coincide. Right: the first minus the second. All values are measured losses, not fitted ones, with one seed per run. At 307M tokens and above, the three fixed runs are among the nine."
%}

{% include figure.liquid
    path="/assets/img/posts/lr_wd_scaling/p2b_product.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=4
    alt="Fitted optimal learning rate times weight decay against training tokens on log axes, with four diamonds labeled 3.7, 3.9, 6.0 and 8.2, a power law with exponent -0.59, and a dashed line with slope -1."
    caption="The product of the fitted optimal learning rate and weight decay against training tokens, on log axes, from the same quadratics as in Figure 1 (one seed per run). The number at each diamond is that product times the number of optimizer steps in the run. The solid line is a power law fitted by least squares in log-log space. The dashed line is my prediction that learning rate × weight decay × optimizer steps stays constant, which fixes its slope at -1. Its constant is fitted by least squares in log space."
%}
