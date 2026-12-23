---
title: "Scaling Laws with Limited Compute"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_2_trail_into_cloud.webp
cover_preview: mt_aspiring_2_trail_into_cloud_preview.webp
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

## Setup

The context and architecture follow [Stanford CS 312: Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Every run keeps the default recipe from the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/)
except for the settings named in each experiment. Every run sees the same
600,000 sequences of 1,024 tokens (614.4M tokens), and only the model changes
along a scaling curve.

The model ladder sets the number of layers to the depth and the hidden size to
$64 \times \text{depth}$. Training compute is $C \approx 6ND$, where $N$ is the
non-embedding parameter count and $D$ the number of training tokens, and
$N \approx 14.5 \times \text{depth} \times \text{width}^2$. With $D$ fixed,
compute relative to d8 is $(\text{depth}/8)^3$.

{% datatable num=1 caption="The model ladder. $N$ is the non-embedding parameter count, and the next column adds the token embedding and the output layer. Tokens/param is the 614.4M training tokens divided by $N$." %}
| Model | Width | $N$ (mil) | $N$ with embeddings (mil) | Compute relative to d8 | Tokens/param |
| ----- | ----- | --------- | ------------------------- | ---------------------- | ------------ |
| d4    | 256   | 3.80      | 5.90                      | 0.125                  | 162          |
| d5    | 320   | 7.42      | 10.05                     | 0.244                  | 83           |
| d6    | 384   | 12.83     | 15.98                     | 0.422                  | 48           |
| d7    | 448   | 20.37     | 24.05                     | 0.670                  | 30           |
| d8    | 512   | 30.41     | 34.61                     | 1.000                  | 20           |
| d9    | 576   | 43.30     | 48.03                     | 1.424                  | 14           |
{% enddatatable %}

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_loss_vs_compute.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Training loss against training FLOPs so far on a log scale, one curve per model size from d1 to d9. Every curve starts flat near 8.8 and then falls, with larger models further right. The d1 curve levels off near 4.4, where the d2 curve crosses below it, and the d3 curve crosses below the d2 curve near 4.2. The curves from d3 to d9 come close together below a loss of about 3.5. The curves end at 4.36, 3.79, 3.44, 3.27, 3.14, 3.04, 2.97, 2.91 and 2.87 from d1 to d9."
    caption="Training loss against the training FLOPs spent so far (6ND, with D the tokens seen so far), from d1 to d9 with the baseline recipe. Each model trains on 614.4M tokens. d1 to d3 trained on a DGX Spark and d4 to d9 on Modal. The loss is averaged over log-spaced groups of steps. One seed per run."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=1
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 2(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 2(a), the baseline recipe at d1 to d3. The fit to d4 to d9 forecasts a final validation loss of 4.867 at d1, 3.888 at d2 and 3.504 at d3. Where do you expect d1 to d3 to land against those forecasts? And how much does each small model's loss curve flatten late in training?
{: .block-warning }

All losses below are the validation loss at the end of training, from one seed each.

## Four scaling recipes

Four recipes are trained from d4 to d9. Each is fit to
$L = aC^{-\alpha} + \epsilon$ on d4 to d7, and d8 and d9 are held out to check
the fit.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2a_scaling.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=2
    alt="Final validation loss against training FLOPs on a log scale, from d4 to d9, for the baseline, constant LR, dropout 0.2 and LR 0.03 recipes, with two fitted curves per recipe: one fit to d4 to d7 and one fit to all six depths. The fit to all six gives α = 0.238 for the baseline, 0.158 for constant LR, 0.057 for dropout 0.2 and 0.345 for LR 0.03."
    caption="Final validation loss from d4 to d9 against training FLOPs (6ND). Shaded lines are fit to all six depths, and the α and ε beside each recipe are from that fit. Dashed lines are fit to d4 to d7 only (filled points) and extrapolated to d8 and d9 (hollow points). Each recipe changes only what its name says from the baseline (peak LR 0.003, linear decay, no dropout), except that constant LR also has no warmup."
%}

d20 is at 15.6 times the compute of d8.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2a_d20.webp"
    class="z-depth-1"
    zoomable=true
    num=3
    alt="Four panels, one per recipe, of final validation loss against training FLOPs on a log scale from d4 to d20. Each panel shows the measured d4 to d9 losses and two power-law fits extended to d20, one to all six depths and one to d4 to d7. The fit to all six predicts a d20 loss of 2.655 for the baseline, 2.929 for constant LR, 2.616 for dropout 0.2 and 2.835 for LR 0.03."
    caption="The two fits of Figure 2 extended to d20. Shaded lines are fit to all six depths. Dashed lines are fit to d4 to d7 only (filled points). The numbers at the line ends are the losses each fit predicts at d20."
%}

## Changing the slope

These runs look for changes that alter the slope of the scaling curve while
keeping it a power law, along both the model axis and the data axis.

**Batch size 256.** The baseline with batch size 256 in place of 64, from d4 to
d8. With the same tokens, this takes a quarter of the optimizer steps.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_bs256.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Two panels comparing batch size 256 with the baseline of 64 from d4 to d8. Left: validation loss against training tokens, where each batch size 256 curve ends above the baseline curve of the same size. Right: final validation loss against training FLOPs. Batch size 256 is above the baseline by 0.072, 0.076, 0.076, 0.076 and 0.095 from d4 to d8."
    caption="Batch size 256 (green) and the baseline with batch size 64 (blue), from d4 to d8. Left: validation loss during training from 200M tokens on, shaded light (d4) to dark (d8). Right: final validation loss against training FLOPs, with the gap to the baseline beside each point. One seed per run."
%}

**Weight decay 0.** The baseline with no weight decay in place of 0.1, from d4
to d9. These runs trained on the DGX Spark, while the baselines trained on Modal.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_wd0_train_val.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=5
    alt="How much higher the loss ends at weight decay 0 than at the baseline's 0.1, for training loss and validation loss, against training FLOPs on a log scale, from d4 to d9. The training loss difference is 0.012, 0.018, 0.029, 0.033, 0.028 and 0.025, and the validation loss difference is 0.014, 0.019, 0.031, 0.035, 0.031 and 0.026."
    caption="How much higher the loss ends without weight decay than with the baseline's weight decay of 0.1, from d4 to d9. Each line compares like with like: training loss minus the baseline's training loss, and validation loss minus the baseline's validation loss. Above zero is worse without weight decay. Training loss is the mean over the last 500 steps, and validation loss is the final value. One seed per point. The weight decay 0 runs trained on the DGX Spark and the baselines on Modal."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_wd0.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Two panels comparing weight decay 0 with the baseline of 0.1 from d4 to d9. Left: validation loss against training tokens, where each weight decay 0 curve starts below the baseline curve of the same size and ends above it. Right: final validation loss against training FLOPs. Weight decay 0 is above the baseline by 0.014, 0.019, 0.031, 0.035, 0.031 and 0.026 from d4 to d9."
    caption="Weight decay 0 (pink) and the baseline with weight decay 0.1 (blue), from d4 to d9. Left: validation loss during training from 200M tokens on, shaded light (d4) to dark (d9). Right: final validation loss against training FLOPs, with the gap to the baseline beside each point. One seed per run. The weight decay 0 runs trained on the Spark and the baselines on Modal, so the gaps include the difference between the machines, which was 0.006 at d8."
%}

**More training tokens at d6.** d6 trained on a quarter, half, one and two times
the default tokens, with linear decay and with a constant LR.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_data_d6.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=7
    alt="Final validation loss of d6 against training tokens from 154M to 1.23B, for linear decay and constant LR."
    caption="Final validation loss of d6 against training tokens, with linear decay and with a constant LR."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_token_ladders.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=8
    alt="Final validation loss against training FLOPs on a log scale, with one line per token budget and one point per model size from d4 to d9. From d4 to d9 the loss falls from 3.483 to 3.190 at 154M tokens, from 3.290 to 2.883 at 614M tokens and from 3.221 to 2.785 at 1.23B tokens."
    caption="Final validation loss against training FLOPs for the d4 to d9 model ladder at 154M, 614M (the baseline) and 1.23B training tokens, with everything else as in the baseline. One seed per point. The 614M runs trained on Modal and the others on the DGX Spark, a difference that was 0.006 at d8."
%}

## Breaking the scaling law

These runs look for changes that move the loss far from a power law.

**LR 0.1.** The baseline with a peak LR of 0.1, from d4 to d9.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_high_lr.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=9
    alt="Final validation loss against training FLOPs on a log scale, with one line per peak learning rate and one point per model size from d4 to d9. The loss is 3.290, 3.155, 3.056, 2.985, 2.925 and 2.883 at LR 0.003 (the baseline), 3.320, 3.202, 3.106, 3.063, 3.017 and 2.978 at LR 0.03, and 3.383, 3.306, 3.227, 3.191, 3.152 and 3.155 at LR 0.1."
    caption="Final validation loss against training FLOPs from d4 to d9, at the baseline's LR of 0.003 and at LR 0.03 and 0.1. One seed per point."
%}

**LR 0.03 with no warmup and no gradient clipping.** The LR 0.03 recipe with
both protections against a high LR removed, from d4 to d8.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_unprotected.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=10
    alt="Final validation loss against training FLOPs on a log scale, with one line per recipe and one point per model size from d4 to d8. The loss is 3.290, 3.155, 3.056, 2.985 and 2.925 for the baseline at LR 0.003, 3.320, 3.202, 3.106, 3.063 and 3.017 at LR 0.03, and 3.326, 3.202, 3.138, 3.061 and 3.037 at LR 0.03 without warmup or gradient clipping."
    caption="Final validation loss against training FLOPs from d4 to d8: the baseline, LR 0.03, and LR 0.03 without warmup or gradient clipping. One seed per point."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_unprotected_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=11
    alt="Two panels of loss against training step for d8, with the baseline at LR 0.003, LR 0.03, and LR 0.03 without warmup or gradient clipping. Left: training loss. Without warmup or clipping it peaks at 19.6 at step 4, and after the start all three runs fall smoothly. Right: validation loss, which ends at 2.925 for the baseline, 3.017 at LR 0.03 and 3.037 at LR 0.03 without warmup or clipping."
    caption="Training d8 with the baseline, LR 0.03, and LR 0.03 without warmup or gradient clipping. Left: training loss at every step (thin) and its 101-step mean (thick), with the first 200 steps in the inset. Right: validation loss, with the first 1,500 steps in the inset. Losses above 5.2 are cut off in the main panels. One seed per run."
%}

**SGD.** SGD in place of AdamW, at the AdamW learning rate of 0.003.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_sgd.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=12
    alt="Final validation loss against model size, for SGD at LR 0.003 at d4, d6, d8 and d9, and for the AdamW baseline from d4 to d9."
    caption="Final validation loss against model size with SGD at LR 0.003, run at d4, d6, d8 and d9, next to the AdamW baseline."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_sgd_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=13
    alt="Two panels of loss against training step for SGD at d4, d6, d8 and d9 and for the AdamW baseline at d8. Left: training loss. Right: validation loss. The SGD training loss starts near 8.8. In both panels the SGD runs reach about 6.5 near step 1,200, rise, and end near 6.6, while the AdamW baseline falls steadily to about 2.9."
    caption="Training with SGD at LR 0.003 at d4, d6, d8 and d9, shaded light to dark, next to the AdamW baseline at d8. Left: training loss at every step (thin) and its 101-step mean (thick). Right: validation loss. The insets zoom in on the SGD runs. One seed per run."
%}

**Repeating a small dataset.** 20,000 sequences repeated for 30 epochs, from d4
to d8. This is the same number of training tokens as the baseline, within 15
optimizer steps, drawn from a thirtieth of the data.

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_repeat.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=14
    alt="Final validation loss against model size from d4 to d8, for 20,000 sequences repeated 30 times and for 600,000 sequences seen once."
    caption="Final validation loss against model size, for 20,000 sequences repeated for 30 epochs and for 600,000 sequences seen once."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_repeat_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=15
    alt="Two panels of loss against training step, on the same y range, for 20,000 sequences repeated for 30 epochs at d4 to d8 and for the d8 baseline. Left: training loss, which falls throughout and ends at 3.089, 2.819, 2.533, 2.223 and 1.888 from d4 to d8, and at 2.899 for the baseline. Right: validation loss. From d5 to d8 it reaches a minimum and then rises, earlier and by more in larger models. It ends at 3.580, 3.699, 3.908, 4.194 and 4.585 from d4 to d8, and at 2.925 for the baseline."
    caption="Training on 20,000 sequences repeated for 30 epochs at d4 to d8, shaded light to dark, next to the d8 baseline, which sees 600,000 sequences once. Left: training loss, averaged over one epoch of the 20,000 sequences (313 steps). Right: validation loss, on the same y range. One seed per run."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_tied.webp"
    class="z-depth-1"
    zoomable=true
    num=16
    alt="Two panels of final validation loss from d4 to d9, with tied embeddings and for the untied baseline. Left: against training FLOPs. From d4 to d9 the tied models end at 3.313, 3.178, 3.079, 3.002, 2.943 and 2.886, and the untied ones at 3.290, 3.155, 3.056, 2.985, 2.925 and 2.883. Right: the same losses against total parameters, which run from 4.85 to 45.67 million with tied embeddings and from 5.90 to 48.03 million without. This panel also shows the untied d3, at 3.18 million parameters and a loss of 3.461."
    caption="Final validation loss with the embedding and output layer sharing one weight, next to the baseline, from d4 to d9. Left: against training FLOPs. Right: against total parameters, counting the embedding and output layer, and the shared weight once, with the d3 baseline added. One seed per run."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_noqknorm_curves.webp"
    class="z-depth-1"
    zoomable=true
    num=17
    alt="Four panels of loss against training step, for d4 (top) and d9 (bottom), with training loss on the left and validation loss on the right. Each shows LR 0.03 without QK-norm, LR 0.03 with it, and the LR 0.003 baseline. Without QK-norm, the d4 loss flattens near 4.9 after about 500 steps and then falls slowly to a validation loss of 4.324. The d9 loss moves between about 5.5 and 6.4 from step 200 to step 7,000 and ends at a validation loss of 5.245. With QK-norm the two sizes end at 3.320 and 2.978, and the baselines at 3.290 and 2.883."
    caption="Training d4 and d9 at LR 0.03 with and without QK-norm, next to the LR 0.003 baseline, which has QK-norm. Left: training loss at every step. Right: validation loss. One seed per run."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_noqknorm_rms.webp"
    class="z-depth-1"
    zoomable=true
    num=18
    alt="Four panels of output RMS against training step at LR 0.03, for d4 (top) and d9 (bottom), with the query projection on the left and the key projection on the right, one line per layer. Without QK-norm the last layer has the largest outputs, peaking at 169 (query) and 127 (key) at d4, and 153 and 122 at d9. With QK-norm the largest values in any layer are 20 and 21 at d4, and 74 and 62 at d9."
    caption="RMS of the query and key projection outputs at LR 0.03 with and without QK-norm, one line per layer, shaded light to dark from the first layer to the last. Logged every 100 steps on one training batch. With QK-norm, these outputs are normalized before attention uses them."
%}

{% include figure.liquid
    path="/assets/img/posts/scaling_laws/p2_depth_only.webp"
    class="z-depth-1"
    zoomable=true
    num=19
    alt="Two panels comparing models of width 256 with 8, 14, 21, 32 and 46 layers against the baseline ladder d4 to d9. Left: validation loss during training. Right: final validation loss against training FLOPs. The models with more layers end at 3.148, 3.063, 3.003, 2.963 and 2.935. The baseline models closest to them in FLOPs, d5 to d9, end at 3.155, 3.056, 2.985, 2.925 and 2.883."
    caption="Adding only layers at width 256, next to the baseline ladder, where width and depth grow together. Both start from d4, which has 4 layers at width 256. Left: validation loss during training. Right: final validation loss against training FLOPs. The runs have 8, 14, 21, 32 and 46 layers. One seed per run."
%}
