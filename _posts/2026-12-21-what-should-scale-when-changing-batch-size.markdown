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

{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32b_wd.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=3
    alt="Two panels. Left: final validation loss against weight decay on a log axis for batch sizes 8, 16, 32 and 64, drawn in light to dark blue, with three or four runs per batch size marked by dots, a quadratic through each set, and a diamond at each minimum. The minima move right as batch size grows. Right: fitted optimal weight decay against batch size on log axes, at about 0.058, 0.108, 0.216 and 0.449, each with a short range bar. They lie on a fitted power law of exponent 0.98, which nearly coincides with the dashed prediction 0.44 (B/64). A dotted orange line with exponent 0.59 lies above them and reaches 0.13 at batch size 8."
    caption="Left: final validation loss against weight decay at four batch sizes, with peak learning rate 0.0015 and 614.4M training tokens. Each dot is one run (one seed). Each curve is a quadratic in log weight decay through the runs at that batch size, and the diamond marks its minimum. The batch size 8 run at weight decay 0.1 was logged locally and has no wandb run. Right: the fitted optimal weight decay from each curve, against batch size, on log axes. Each bar spans the 16th to 84th percentile of the optimum over 20,000 refits, each with Gaussian noise of standard deviation 0.0024 added to every loss. That is the seed-to-seed spread measured at batch size 64 and learning rate 0.003. The dashed line is the prediction 0.44 (B/64), set at batch size 64 and not fitted. The solid line is a power law fitted by least squares to the four diamonds. Its exponent is 0.98, and 0.94 to 1.04 over the refits. The dotted line replaces the exponent 1 with 0.59, the exponent fitted in Problem 2(b), and gives 0.13 at batch size 8 (open circle). These runs used PyTorch 2.14.1 with custom kernels, and the batch size 8 to 32 runs in Figure 1 used PyTorch 2.9.1 without them. The batch size 8 run at weight decay 0.1 has the same settings as the batch size 8 run at learning rate 0.0015 in Figure 1, and ended 0.006 higher (2.943 against 2.937)."
%}
