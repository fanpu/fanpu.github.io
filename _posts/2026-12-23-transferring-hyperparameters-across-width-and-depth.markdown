---
title: "Transferring Hyperparameters Across Width and Depth"
published: false
layout: distill
tags: [machine-learning]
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
    path="/assets/img/posts/width_depth_transfer/p41a_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=1
    alt="Two panels, Kaiming in orange and standard µP in blue, of validation loss after five updates against base learning rate on a log axis, for widths 640, 2,560 and 5,120 in light to dark shades. Kaiming's minima move left as width grows, from about 0.0012 at width 640 to about 0.00005 at width 5,120. Standard µP's three minima sit between 0.0015 and 0.0017, and its loss is lower at larger width."
    caption="Validation loss on 64 fixed sequences after five updates, against base learning rate, for Kaiming initialization (left) and standard µP (right) at widths 640, 2,560 and 5,120 and depth 2. Every run trains on the same five batches at a constant learning rate, with no warmup, weight decay or clipping. Each dot is one run with one seed. Each curve is a quadratic in log learning rate through the best run and its two neighbors, and the diamond marks its minimum. The Kaiming grids were moved down in proportion to 1/width."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=1
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(a). Over five updates at depth 2, how well do Kaiming initialization and standard µP transfer their best base learning rate across widths 640, 2,560 and 5,120? For each, how far do you expect the best learning rate to move between width 640 and width 5,120?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41a_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Two panels against width on a log axis. Left: fitted optimal base learning rate. Standard µP is flat near 0.0016, with a fitted slope of −0.04. Kaiming falls from 0.0012 to 0.000054, a slope of −1.48, below a dashed 1/width line drawn from its value at width 640. Right: best measured loss. Kaiming's rises from 6.89 to 7.22, and standard µP's falls from 6.69 to 6.50."
    caption="Left: the fitted optimal base learning rate at each width, which is the diamond of Figure 1, on log axes. Dots mark the best sampled learning rate. Each slope comes from a least-squares power law through the three diamonds. The dashed line scales Kaiming's optimum at width 640 by 1/width, and is calculated, not fitted. Right: the loss of the best sampled run at each width. One seed per run."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=2
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(a). If the best base learning rate follows a power law in width, what exponent do you expect for Kaiming and for standard µP? Does the parameterization that transfers its learning rate better also reach the lower loss after five updates?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41b_readout_probes.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=3
    alt="Eight panels in two rows, Kaiming above and standard µP below, each tracing one quantity through updates 0 to 5 at widths 640, 2,560 and 5,120. Logit RMS starts at 1.0 at every width under Kaiming, and at 0.90, 0.45 and 0.32 under µP, which ends between 1.1 and 1.3. The final RMSNorm output RMS stays near 1 in every run. Its movement after five updates falls with width under Kaiming, to 1.06, 0.65 and 0.54, and stays between 0.85 and 0.97 under µP. ω_move of the readout sits between 0.50 and 0.53 in every run, on the no-alignment line."
    caption="Readout probes through the five updates, each from the run at that width's best sampled learning rate in Figure 1, measured on 8 fixed validation sequences. The columns are the RMS of the logits, the RMS of the final RMSNorm output before the readout multiplier, that output's movement M_t from initialization, and ω_move, which measures how aligned the initial readout weights are with the change in that output. Gray lines mark the no-alignment (1/2) and full-alignment (1) values of ω_move, which is not defined at update 0."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=3
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(b). At each width's best learning rate, how do you expect the logit RMS and the movement of the final RMSNorm output to change with width, under Kaiming and under standard µP? Will $$\omega_{\text{move}}$$ of the readout sit nearer the no-alignment value 1/2 or the full-alignment value 1?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41b_alignment.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=4
    alt="Two rows, Kaiming and standard µP, of update alignment α_upd for the query, key, value, attention-output, gate, up and down matrices of both blocks and for the readout, at widths 640, 2,560 and 5,120. Every value lies between 0.6 and 0.95, between the no-alignment line at 1/2 and the full-alignment line at 1. Values rise from update 1 to update 5, most for the second block's gate and up matrices and for the readout. The attention-output matrices are the most aligned in both blocks."
    caption="Update alignment α_upd of each matrix at update 1 (open circles) and update 5 (filled dots), from the same runs as Figure 3. Each value uses the matrix's actual update, its pre-update input and its fan-in. A vertical line joins each matrix's two values. Gray lines mark no alignment (1/2) and full alignment (1)."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=4
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(b). Will each matrix's update alignment $$\alpha_{\text{upd}}$$ sit nearer 1/2 (no alignment) or 1 (full alignment), and will it change between update 1 and update 5? Which of the derivation's alignment assumptions do you expect the measurements to support?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41c_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=5
    alt="Three panels, standard µP in blue, Depth-µP in orange and CompleteP in green, of validation loss after five updates against base learning rate on a log axis, for depths 2, 100 and 1,000 at width 64 in light to dark shades. Every curve falls slowly to its lowest run, at 0.016 to 0.032, and then rises steeply. Under standard µP the depth 100 and 1,000 curves sit above depth 2 near their minima. Under Depth-µP the runs at 0.032 end at 9.7 at depth 100 and 11.1 at depth 1,000, above the top of the axis. Under CompleteP the three depths nearly overlap up to 0.016."
    caption="Validation loss on 64 fixed sequences after five updates, against base learning rate, at width 64 for standard µP (left), Depth-µP (middle) and CompleteP (right) at depths 2, 100 and 1,000. All three use the µP width rules and differ in how the residual multiplier, block learning rate and Adam epsilon scale with depth. At depth 2 they are the same model, so one sweep is drawn in every panel. Each dot is one run with one seed. Each curve is a quadratic in log learning rate through the best run and its two neighbors, and the diamond marks its minimum. Where the loss rises steeply just past the best run, as for Depth-µP at depth 100, that minimum sits below every run. Runs above a loss of 9.2 sit on the top edge as triangles, with their loss written beside them."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=5
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(c). Of standard µP, Depth-µP and CompleteP, which do you expect to transfer its best base learning rate most reliably across depths 2, 100 and 1,000, at width 64?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41c_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=6
    alt="Two panels against depth on a log axis. Left: fitted optimal base learning rate, 0.023 at depth 2 for all three prescriptions. Standard µP goes to 0.018 at depth 100 and 0.027 at depth 1,000, Depth-µP to 0.019 and 0.018, and CompleteP to 0.014 and 0.015. Right: best measured loss, 6.80 at depth 2. Standard µP rises to 7.02 and 7.04, CompleteP to 6.83 and 6.82, and Depth-µP dips to 6.79 at depth 100 and rises to 6.85 at depth 1,000."
    caption="Left: the fitted optimal base learning rate at each depth, which is the diamond of Figure 5, on log axes. Dots mark the best sampled learning rate. Depth 2 is one sweep, shared by all three prescriptions. Right: the loss of the best sampled run at each depth. One seed per run."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=6
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(c). For each prescription, how far do you expect the best base learning rate to move from depth 2 to depth 1,000? Does better learning rate transfer imply lower loss after five updates?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41d_residual.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=7
    alt="Six panels in three columns, standard µP, Depth-µP and CompleteP, tracing two quantities through five updates on log axes at depths 2, 100 and 1,000. Top row, residual-stream RMS before the final RMSNorm: under standard µP it grows with depth, to about 460 at depth 100 and about 12,600 at depth 1,000 after five updates, against about 15 at depth 2. Under Depth-µP and CompleteP it ends between 4 and 7 at depths 100 and 1,000. Bottom row, the last block's feedforward output RMS before c_L: under Depth-µP at depths 100 and 1,000 it stays between 0.5 and 0.9, under CompleteP it grows to 4 to 7, and under standard µP to 10 to 27."
    caption="Width 64. Each line is the run at that depth's best sampled learning rate in Figure 5, measured on 8 fixed validation sequences. At depth 2 the three prescriptions are the same model, so the same run appears in every column. Top: RMS of the residual stream just before the final RMSNorm. Bottom: RMS of the last block's feedforward output before it is multiplied by the residual multiplier c_L."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=7
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(d), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(d). At each depth's best learning rate, how do you expect the residual-stream RMS before the final RMSNorm, and the branch output before $$c_L$$, to change from depth 2 to 1,000 under standard µP, Depth-µP and CompleteP? Can similar normalized activations hide a growing residual stream?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p41d_movement.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=8
    alt="Nine panels in three columns, standard µP, Depth-µP and CompleteP, tracing three quantities through five updates at depths 2, 100 and 1,000. Top row, movement of the normalized features at the midpoint: under standard µP it grows with depth, to 1.16, 1.35 and 1.51 after five updates, and under Depth-µP and CompleteP it ends between 0.81 and 0.98 at depths 100 and 1,000. Middle row, the same at the last layer: every run ends between 1.15 and 1.27. Bottom row, ω_move of the readout: every run sits at 0.50, on the no-alignment line."
    caption="Width 64, from the same runs as Figure 7. Movement M_t of the normalized residual-stream features from initialization, at the midpoint (the input of block L/2 after its RMSNorm) and at the last layer (the input of block L−1 after its RMSNorm), and ω_move of the readout. At depth 2 both positions are block 1. Gray lines mark the no-alignment (1/2) and full-alignment (1) values of ω_move."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=8
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.1(d), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.1(d). How do you expect the movement of the normalized features at the midpoint and at the last layer to change from depth 2 to 1,000 under each prescription? Where will $$\omega_{\text{move}}$$ of the readout sit relative to 1/2 and 1?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42a_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=9
    alt="Two panels, course baseline in orange on the left and µP in blue on the right, showing final validation loss at 153.6M tokens against peak base learning rate on a log axis for widths 128, 256 and 512 (supplied, dashed) in light to dark shades. A vertical dashed line marks the source learning rate 0.003. Under the course baseline the fitted minima shift right as width shrinks, from 0.0024 at width 512 to 0.0042 at 256 and 0.0076 at 128. Under µP all three minima stay clustered between 0.0021 and 0.0025 near the source learning rate."
    caption="Final validation loss at 153.6M tokens (2,344 updates, batch 64) against peak base learning rate for the course baseline (left) and µP (right) at widths 128, 256 and 512, one seed per run. Each solid curve and diamond shows the 3-point local quadratic fit through that sweep's best sampled run and its two neighbors. The vertical dashed line marks Problem 1's best sampled learning rate at width 512 (0.003). Width 512 (dashed) is the course-supplied sweep trained on Modal with PyTorch 2.6.0, whereas widths 128 and 256 ran on the Spark with PyTorch 2.14.1 (measured +0.0096 higher at width 512, LR 0.003)."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=9
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(a), longer training at 153.6M tokens (batch 64, 2,344 updates, reference width 512). Does Problem 1's best sampled learning rate at width 512 (0.003) transfer to widths 128 and 256 under the course baseline and under µP? For each prescription, where do you expect the best learning rate to sit at widths 128 and 256?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42b_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=10
    alt="Three panels summarizing width transfer at 153.6M tokens. Left: fitted optimal base learning rate against width on log axes, extended dashed to held-out width 1,024. Course baseline falls with slope −0.84 (predicting 0.00132 at width 1,024), while µP stays nearly flat with slope +0.08 (predicting 0.00261). Middle: fitted minimum validation loss (solid) and measured loss at transferred LR 0.003 (dashed) against width. Right: loss above each width's best measured run at widths 128 and 256. At transferred LR 0.003 baseline loses +0.065 at width 128, but after tuning LR baseline beats µP by 0.007 at width 128 and 0.005 at width 256."
    caption="Left: 3-point fitted optimal base learning rates (diamonds) and best sampled learning rates (dots) against width, with least-squares power laws over widths 128, 256 and 512 extended to held-out width 1,024 (open squares). Vertical bars show 16th to 84th percentile ranges under seed noise of SD 0.0024. The dotted line scales width 512's fitted optimum as 1/n. Middle: fitted minimum loss (solid, diamonds) and measured loss at transferred LR 0.003 (dashed, open circles); width 512 is the supplied Modal run (~0.010 lower than the Spark environment). Right: measured loss above each width's best run at widths 128 and 256 (same Spark environment)."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=10
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(b). Over 153.6M tokens at widths 128 and 256, does the prescription with better learning-rate transfer also achieve the lower validation loss after tuning the learning rate? How do you expect this comparison to differ from the five-step test in Problem 4.1(a)?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42a_alignment.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=11
    alt="Six panels in two rows (course baseline in orange above, µP in blue below) and three columns tracing alignment from update 2 to 2,344 on a log axis at source LR 0.003 for widths 128, 256 and 512. Hidden-matrix update alignment α_upd (median and interquartile range across 56 matrices) and readout α_upd both climb to 0.90–0.98 around update 10, then decay across the rest of training to 0.58–0.64 by update 2,344. Readout ω_move stays flat at 0.50 on the no-alignment line throughout training in every run."
    caption="Update alignment α_upd and readout–feature-change alignment ω_move throughout training at the transferred source learning rate 0.003, measured on 8 fixed validation sequences. Top row: course baseline; bottom row: µP. Left column: median (solid) and interquartile range (band) of α_upd across all 56 hidden matrices. Middle column: α_upd of the readout matrix. Right column: ω_move of the initial readout against the cumulative change in the final RMSNorm output. Width 512 is the supplied reference run. Update 1 has learning rate 0 and is omitted."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=11
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(a). Beyond the first five updates, how do you expect hidden-matrix and readout update alignment $$\alpha_{\text{upd}}$$, and readout–feature-change alignment $$\omega_{\text{move}}$$, to evolve over 2,344 updates at the source learning rate 0.003?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42a_gradients.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=12
    alt="Eight panels in two rows (course baseline in orange above, µP in blue below) and four columns tracing normalization and clipping diagnostics from update 1 to 2,344 on a log axis at source LR 0.003 for widths 128, 256 and 512. Block 0 input RMSNorm output starts at 0.92, 0.77 and 0.52 under baseline (as G/n crosses sqrt(epsilon)) and at 0.52 for all widths under µP. Pre-clipping gradient norms at step 1 grow with width under baseline (4.4 to 15.8) and shrink with width under µP (35.4 to 15.8), with embeddings contributing 93% to 99.5% of the squared gradient norm. Clipping is heaviest at µP width 128 (coefficient 0.028) and turns off everywhere by step 234."
    caption="Normalization and gradient-clipping diagnostics at source learning rate 0.003 (RMSNorm ε = 10⁻⁵, global gradient clip = 1). Columns from left to right: RMS of the first block's input RMSNorm output, pre-clipping global gradient norm (log scale), fraction of squared gradient norm coming from the token embeddings, and the applied gradient clipping coefficient. Width 512 is the supplied reference run."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=12
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(a). With RMSNorm $$\epsilon = 10^{-5}$$ and global gradient clipping at 1 held fixed, how do you expect the baseline's $$G/n$$ embedding scale versus µP's $$G/n_0$$ scale to affect early pre-clipping gradient norms, the embedding's share of the squared gradient norm, and gradient clipping across widths 128, 256 and 512?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42c_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=13
    alt="Two panels, course baseline in orange on the left and µP in blue on the right, showing final validation loss at 153.6M tokens against peak base learning rate on a log axis at held-out width 1,024. Dots are a factor-of-2 sweep (0.000375 to 0.003 for the baseline, 0.00075 to 0.006 for µP), a filled square is the run at the power-law prediction, and dotted and dashed vertical lines mark the predicted learning rate and the source learning rate 0.003. Baseline: the fitted optimum is 0.00120, the run at the predicted 0.00132 ends at 3.115, the best run, at 0.0015, ends at 3.111, and the run at 0.003 ends at 3.215. µP: the fitted optimum is 0.00238, the run at the predicted 0.00261 ends at 3.094 and is the lowest, and the run at 0.003 ends at 3.096."
    caption="Final validation loss at 153.6M tokens (2,344 updates, batch 64) against peak base learning rate at held-out width 1,024 for the course baseline (left) and µP (right), one seed per run, all on the Spark with PyTorch 2.14.1. Each curve and diamond shows the quadratic fit in log learning rate through the best sweep run and its two neighbors. The fit does not use the run at the predicted learning rate (square). The predicted learning rates come from the power laws fitted to widths 128, 256 and 512 in Figure 10."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=13
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(c), held-out width 1,024 at 153.6M tokens. The power laws fitted to the optimal learning rates at widths 128, 256 and 512 in Problem 4.2(b) predict an optimal base learning rate of 0.00132 for the course baseline and 0.00261 for µP at width 1,024. How close do you expect each prediction to land to the fitted optimum of a local learning rate sweep at width 1,024?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42c_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=14
    alt="Three panels. Left: fitted optimal base learning rate against width on log axes, with the power laws from widths 128, 256 and 512 extended dashed to width 1,024. At width 1,024 the open squares are the predictions (0.00132 for the baseline, 0.00261 for µP) and the filled diamonds the fitted optima (0.00120 and 0.00238), so each prediction is about 1.1 times the fit. Middle: fitted minimum loss (solid) and measured loss at 0.003 (dashed) against widths 128 to 1,024. At width 1,024 the baseline's run at 0.003 sits about 0.11 above its fitted minimum and µP's about 0.008 above. Right: loss above each prescription's own best run at width 1,024. The baseline loses 0.004 at its predicted learning rate and 0.104 at 0.003. µP's run at its predicted learning rate is its best run, and 0.003 loses 0.002."
    caption="Left: 3-point fitted optimal base learning rates (diamonds) and best sampled learning rates (dots) against width, with the power laws over widths 128, 256 and 512 extended to held-out width 1,024 (open squares, the predictions). The fitted optima at 1,024 are drawn just right of the squares so both show. Vertical bars show 16th to 84th percentile ranges under seed noise of SD 0.0024. Middle: fitted minimum loss (solid, diamonds) and measured loss at the transferred learning rate 0.003 (dashed, open circles). Width 512 is the supplied Modal run (about 0.010 lower than the Spark environment). Right: measured loss above each prescription's own best run at width 1,024, at the predicted learning rate (filled squares) and at 0.003 (open circles)."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=14
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(c). At width 1,024, how much loss do you expect each prescription to lose at its predicted learning rate and at the directly transferred 0.003, compared with its best run? Does fitting the width dependence improve on direct transfer?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42d_loss_vs_lr.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=15
    alt="Three panels, standard µP in blue, Depth-µP in green and CompleteP in pink, showing final validation loss at 153.6M tokens against peak base learning rate 0.0015, 0.003 and 0.006 (plus 0.00075 for Depth-µP at depth 4 and CompleteP at depth 16) on a log axis at width 512, for depths 4, 8 (supplied, dashed) and 16 in light to dark shades. A vertical dashed line marks the source learning rate 0.003. Loss falls with depth in every panel, from about 3.32 at depth 4 to 3.23 at depth 8 and 3.16 to 3.17 at depth 16. The fitted minima stay between 0.0020 and 0.0027. Depth-µP at depth 4 and CompleteP at depth 16 have their lowest run at 0.0015."
    caption="Final validation loss at 153.6M tokens (2,344 updates, batch 64) against peak base learning rate at width 512 under standard µP (left), Depth-µP (middle) and CompleteP (right), with reference depth 8, one seed per run. Each solid curve and diamond shows the quadratic fit in log learning rate through the three runs centered on the lowest run at that depth. Depth 8 (dashed) is the same model under all three rules: the course-supplied sweep trained on Modal with PyTorch 2.6.0, whereas depths 4 and 16 ran on the Spark with PyTorch 2.14.1 (measured +0.0096 higher at depth 8, LR 0.003). For Depth-µP at depth 4 and CompleteP at depth 16 the lowest run is at 0.0015, so each has an extra run at 0.00075 and its fit is centered on 0.0015."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=15
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(d), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(d), depth transfer at width 512 and 153.6M tokens with reference depth 8. Does Problem 1's best sampled learning rate (0.003) transfer to depths 4 and 16 under standard µP, Depth-µP and CompleteP? For each rule, where do you expect the best learning rate to sit at depths 4 and 16?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/width_depth_transfer/p42d_optima.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=16
    alt="Three panels summarizing depth transfer at width 512. Left: fitted optimal base learning rate against depth 4, 8 and 16 on log axes. Standard µP moves least, from 0.0026 to 0.0024 to 0.0022. Depth-µP rises from 0.0020 to 0.0027 and CompleteP falls from 0.0026 to 0.0020. Middle: fitted minimum loss (solid) and measured loss at 0.003 (dashed) fall from about 3.32 at depth 4 to 3.16 to 3.17 at depth 16 for all three rules. Right: loss above each depth's best run. At depth 4 standard µP is best and Depth-µP is 0.014 behind; at depth 16 Depth-µP is best and standard µP and CompleteP are 0.011 and 0.013 behind. Training at 0.003 costs at most 0.005 relative to a rule's own best run."
    caption="Left: fitted optimal base learning rates (diamonds) and best sampled learning rates (dots) against depth for the three depth rules, with vertical bars for the 16th to 84th percentile under seed noise of SD 0.0024. Depth 8 (black) is shared by all three rules. Middle: fitted minimum loss (solid, diamonds) and measured loss at the transferred learning rate 0.003 (dashed, open circles); depth 8 is the supplied Modal run (about 0.010 lower than the Spark environment). Right: measured loss above the best run at each depth, for every rule's best run (filled) and its run at 0.003 (open), at depths 4 and 16 (same Spark environment)."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=16
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A2 Problem 4.2(d), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A2 Problem 4.2(d). After fitting each loss–learning rate curve, does a depth correction (Depth-µP or CompleteP) improve learning-rate transfer over standard µP, the tuned loss, or both? How much loss do you expect each rule to lose at the transferred 0.003 compared with its best run?
{: .block-warning }
