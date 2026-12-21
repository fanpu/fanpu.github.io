---
title: "What Should Scale When Changing Batch Size?"
published: false
layout: distill
tags: [machine-learning]
cover: twizel_high_country_salmon_farm.webp
cover_preview: twizel_high_country_salmon_farm_preview.webp
caption: Twizel, New Zealand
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
    path="/assets/img/posts/batch_size_scaling/p32a_loss_vs_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Final validation loss against peak learning rate on a log axis for batch sizes 8, 16, 32 and 64, drawn in light to dark blue, with three runs per batch size marked by dots, a quadratic through each set of three, and a diamond at each minimum."
    caption="Final validation loss against peak learning rate for AdamW at four batch sizes, with weight decay 0.1 and 614.4M training tokens. Each dot is one run (one seed). Each curve is a quadratic in log learning rate through the three runs at that batch size, and the diamond marks its minimum. At learning rate 0.00075, the dots for batch sizes 8 and 16 nearly coincide. The batch size 64 runs are the course's, trained on a different machine and PyTorch version from the others."
%}

{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32a_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Two panels against batch size on a log axis. Left: fitted optimal learning rate at batch sizes 8, 16, 32 and 64, with a power law of exponent 0.55 and a dashed square-root rule. Right: lowest final validation loss at each batch size, labeled 2.937, 2.923, 2.918 and 2.926."
    caption="Left: fitted optimal learning rate against batch size, on log axes. Each diamond is the minimum of one quadratic from Figure 1. The solid line is a power law fitted by least squares to the four diamonds, with R² computed in log-log space. The dashed line is the square-root rule, set to 0.003 at batch size 64 and not fitted. Right: the lowest measured final validation loss among the three learning rates at each batch size. There is one seed per run, and the batch size 64 runs are the course's."
%}
