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

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32a_loss_vs_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Final validation loss against peak learning rate on a log axis for batch sizes 8, 16, 32 and 64, drawn in light to dark blue, with three runs per batch size marked by dots, a quadratic through each set of three, and a diamond at each minimum."
    caption="Final validation loss against peak learning rate for AdamW at four batch sizes, with weight decay 0.1 and 614.4M training tokens. Each dot is one run (one seed). Each curve is a quadratic in log learning rate through the three runs at that batch size, and the diamond marks its minimum. At learning rate 0.00075, the dots for batch sizes 8 and 16 nearly coincide. The batch size 64 runs are the course's, trained on a different machine and PyTorch version from the others."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=1
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 3.2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 3.2(a). With weight decay fixed at 0.1 and 614.4M training tokens, how does the best peak learning rate change from batch 8 to batch 64? How does the best loss change?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32a_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Two panels against batch size on a log axis. Left: fitted optimal learning rate at batch sizes 8, 16, 32 and 64, with a power law of exponent 0.55 and a dashed square-root rule. Right: lowest final validation loss at each batch size, labeled 2.937, 2.923, 2.918 and 2.926."
    caption="Left: fitted optimal learning rate against batch size, on log axes. Each diamond is the minimum of one quadratic from Figure 1. The solid line is a power law fitted by least squares to the four diamonds, with R² computed in log-log space. The dashed line is the square-root rule, set to 0.003 at batch size 64 and not fitted. Right: the lowest measured final validation loss among the three learning rates at each batch size. There is one seed per run, and the batch size 64 runs are the course's."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=2
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 3.2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 3.2(a). If the best peak learning rate follows a power law in batch size, what exponent do you expect? At a fixed 614.4M tokens, is the best loss lower at small or at large batch?
{: .block-warning }

{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32b_wd.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=3
    alt="Two panels. Left: final validation loss against weight decay on a log axis for batch sizes 8, 16, 32 and 64, drawn in light to dark blue, with three or four runs per batch size marked by dots, a quadratic through each set, and a diamond at each minimum. The minima move right as batch size grows. Right: fitted optimal weight decay against batch size on log axes, at about 0.058, 0.108, 0.216 and 0.449, each with a short range bar. They lie on a fitted power law of exponent 0.98, which nearly coincides with the dashed prediction 0.44 (B/64). A dotted orange line with exponent 0.59 lies above them and reaches 0.13 at batch size 8."
    caption="Left: final validation loss against weight decay at four batch sizes, with peak learning rate 0.0015 and 614.4M training tokens. Each dot is one run (one seed). Each curve is a quadratic in log weight decay through the runs at that batch size, and the diamond marks its minimum. The batch size 8 run at weight decay 0.1 was logged locally and has no wandb run. Right: the fitted optimal weight decay from each curve, against batch size, on log axes. Each bar spans the 16th to 84th percentile of the optimum over 20,000 refits, each with Gaussian noise of standard deviation 0.0024 added to every loss. That is the seed-to-seed spread measured at batch size 64 and learning rate 0.003. The dashed line is the prediction 0.44 (B/64), set at batch size 64 and not fitted. The solid line is a power law fitted by least squares to the four diamonds. Its exponent is 0.98, and 0.94 to 1.04 over the refits. The dotted line replaces the exponent 1 with 0.59, the exponent fitted in Problem 2(b), and gives 0.13 at batch size 8 (open circle). These runs used PyTorch 2.14.1 with custom kernels, and the batch size 8 to 32 runs in Figure 1 used PyTorch 2.9.1 without them. The batch size 8 run at weight decay 0.1 has the same settings as the batch size 8 run at learning rate 0.0015 in Figure 1, and ended 0.006 higher (2.943 against 2.937)."
%}

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/batch_size_scaling/p32b_transfer.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=4
    alt="Two panels, batch 128 and batch 256, of final validation loss against the setting each hypothesis scales. Hypothesis i (green) varies peak learning rate at weight decay 0.1, and hypothesis ii (blue) varies weight decay at peak learning rate 0.0015. Both are drawn relative to their predicted setting, which is a dashed line. At both batch sizes the blue runs sit below the green ones: the best hypothesis ii run is 0.024 lower at batch 128 and 0.049 lower at batch 256, and its best run is the predicted weight decay, while hypothesis i's predicted learning rate is not its best run."
    caption="Test runs of the two hypotheses at batch 128 and 256, one seed each. Hypothesis i keeps weight decay at 0.1 and scales peak learning rate by the power law fitted at batch 8 to 64 (top axis, green). Hypothesis ii keeps peak learning rate at 0.0015 and scales weight decay in proportion to batch size (bottom axis, blue). The two axes are aligned so that both predictions sit on the dashed line. Curves are quadratic fits in log setting, diamonds their minima, and bars the 16th to 84th percentile of the minimum under seed noise of SD 0.0024. At batch 256 hypothesis i has two runs and no fit."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=4
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 3.2(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 3.2(b), test runs of both hypotheses at batch 128 and 256. Hypothesis i keeps weight decay at 0.1 and takes the peak learning rate from the power law fitted in 3.2(a). At batch 128, is that learning rate better than half or double it? At batch 256, is it better than A1's best learning rate of 0.003? Hypothesis ii keeps peak learning rate at 0.0015 and scales weight decay in proportion to batch size, giving 0.88 at batch 128 and 1.76 at batch 256. Is the predicted weight decay the best of half, predicted and double? Which hypothesis reaches the lower loss at each batch size?
{: .block-warning }
