---
title: "Training Nondeterminism"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_4_lakeside_trail.webp
cover_preview: mt_aspiring_4_lakeside_trail_preview.webp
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

## Why Do Two Identical Runs Differ?

When a change to a training recipe improves the loss by 0.003, is that a real
improvement, or would you have gotten it just by running the same recipe again?
To answer this, we need to know how much the final loss varies between runs
where nothing meaningful has changed.

In a standard training run, there are three sources of randomness:

- **Initialization**: the model seed sets the starting weights
- **Data order**: the data seed sets the order in which training sequences are seen
- **Hardware nondeterminism**: floating point addition is not associative, so
  $(a + b) + c$ and $a + (b + c)$ can differ in the last few bits. Some GPU operations
  add numbers in an order that changes from run to run, so even two runs with the same
  seeds can drift apart

In this post, we measure how much the loss varies when all three change together,
how much each one contributes on its own, and whether the choice of
hyperparameters makes runs more or less noisy.

## Setup

We use the same default d8 recipe as the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), trained on 614.4M tokens.
To vary one source at a time, we change only the model seed, only the data seed, or
neither. As a control, we also train two runs with PyTorch's deterministic mode turned on,
which forces GPU operations to give the same result every time.

### What deterministic mode changes

Deterministic mode is the following six settings. The comments give the defaults in PyTorch 2.6, which
our other runs use:

```python
torch.use_deterministic_algorithms(True)           # default: False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # default: not set
torch.backends.cudnn.benchmark = False             # default: False
torch.backends.cudnn.deterministic = True          # default: False
torch.backends.cuda.matmul.allow_tf32 = False      # default: False
torch.backends.cudnn.allow_tf32 = False            # default: True
```

- [**`use_deterministic_algorithms`**](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)
  makes PyTorch use a deterministic version of each operation, and raise an error if it
  knows there isn't one. In our model, this changes the embedding gradient. Every
  occurrence of a token adds to the same row of the embedding matrix. By default, the
  compiled model does these additions in parallel with atomic adds, in whatever order the GPU threads
  arrive. In deterministic mode, it sorts the additions by row first.
- [**`CUBLAS_WORKSPACE_CONFIG`**](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)
  controls the scratch memory of cuBLAS, NVIDIA's matrix multiply library. When
  several GPU streams run at once, cuBLAS may pick a different implementation depending on
  the scratch memory available. `:4096:8` gives it a fixed pool of eight 4,096 KiB buffers, which
  prevents this. With `use_deterministic_algorithms` on, PyTorch raises an error on matrix multiplies if this is not set.
- **`cudnn.benchmark`** makes cuDNN, NVIDIA's deep learning library, time several convolution
  algorithms and keep the fastest, which can differ between runs. It is already off by default.
- **`cudnn.deterministic`** makes cuDNN use only deterministic convolution algorithms. Our
  model has no convolutions, so neither this nor `cudnn.benchmark` should matter here.
- **`allow_tf32`** lets the GPU round 32-bit inputs to TF32, which keeps 10 bits of mantissa
  instead of 23, for faster matrix multiplies (`matmul`) and convolutions (`cudnn`). This affects precision,
  not whether a run repeats. The `matmul` one is already off by default, and
  the `cudnn` one only matters for cuDNN operations, which we don't use.

So only the first two settings should matter for our runs.

## How Much Does the Loss Vary?

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_full_curves_sources.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=1
    alt="Grid of loss curves with one column per group of runs: all three sources, model seed, data seed, hardware and deterministic. Training and validation loss look the same in every column. In the bottom row, zoomed in on the last 5% of training, the runs of each group can be told apart, and the two deterministic runs are one line."
    caption="Loss curves of every run at the default settings, with one column for each thing that differs between the runs. Top: training loss at every step (light) and its average between validations (dark). Middle: validation loss. Bottom: validation loss zoomed in on the last 5% of training, with one shade per run. The top two rows have log loss axes. The two deterministic runs are identical and draw as one line."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=1
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problems 3(a) and 3(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problems 3(a) and 3(b). How far apart do the loss curves of repeated default d8 runs end up when the model seed, the data seed and the hardware all vary? When only one of them varies, which one moves the curves most?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_curves.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Left: validation loss minus the mean of ten runs against training tokens, with the runs that end highest and lowest highlighted. Right: standard deviation across the ten runs against training tokens on log axes, for training and validation loss. Both fall from above 0.01 early in training to below 0.005 at the end."
    caption="Loss during training for ten default d8 runs with different model and data seeds. Left: validation loss minus the mean of the ten runs. Right: standard deviation across the ten runs. Training loss is averaged over the steps between validations."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=2
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 3(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 3(a). Across ten default runs with different model and data seeds, how does the spread of the loss change over training? How large is the standard deviation of the final validation loss?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_final_distribution.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Normal quantile plot of final validation loss with ten points for the default and ten for learning rate 0.009. Nearly all points lie inside the gray band around the diagonal line."
    caption="The ten final validation losses at the default settings and at learning rate 0.009, standardized within each setting, against the quantiles of a normal distribution. The line is a perfect match, and the band holds 95% of simulated normal samples of ten at each position."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=3
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 3(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 3(a). What shape do you expect the distribution of the final validation loss across ten seeds to have, at the default settings and at learning rate 0.009?
{: .block-warning }

## Where Does the Variation Come From?

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variation_sources.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=4
    alt="Dot plot of final validation loss for five groups of runs. All three sources: 2.926 to 2.933. Model seed only: 2.924 to 2.930. Data seed only: 2.925 to 2.928. Hardware only: 2.925 to 2.927. The two deterministic runs are level at 2.928."
    caption="Final validation loss of each run at the default settings, grouped by what differs between the runs. The star is the default run, which belongs to the three middle groups. Dots are moved sideways only so they don't overlap."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=4
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problems 3(a) and 3(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problems 3(a) and 3(b). What range of final validation loss do you expect when all three sources vary? What fraction of that range does the model seed, the data seed or the hardware give on its own?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_diff_default.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=5
    alt="Grid of ten panels of loss minus the default run's loss over training, one column per source of variation, with training loss on top and validation loss below. Differences are largest at the start of training in every column."
    caption="Each run's loss minus the default run's loss at the same step. Training loss (top) is averaged over the steps between validations. The vertical axis is linear within ±0.01 and logarithmic beyond. The two deterministic runs are identical and draw as one line."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=5
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 3(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 3(b). For a run that differs from the default run in only one source of variation, how does the gap between their losses change over training, and when is it largest?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variance_sources.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=6
    alt="Left: standard deviation of validation loss against training tokens for each source, falling over training. Right: final variance per source with interval bars that overlap heavily. The additive prediction and the measured variance of all three sources are both about 7 millionths."
    caption="Left: standard deviation of validation loss across runs during training. Right: variance of the final validation loss with 95% intervals. The additive prediction is model seed plus data seed minus hardware variance, because the seed runs also contain hardware noise. Its interval extends below zero, and its line has gaps where the prediction is negative."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=6
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 3(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 3(b). What fraction of the full variance does the model seed, the data seed or the hardware give on its own? Do the three variances add up to the variance when all three vary together?
{: .block-warning }

## Do Hyperparameters Change the Variation?

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variation_settings.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=7
    alt="Dot plot of final validation loss around the mean of each setting. The standard deviations are 0.0024 for the default, 0.0054 for learning rate 0.009, 0.0019 for batch size 16, 0.0009 for depth 6 and 0.0010 for twice the tokens."
    caption="Final validation loss of each run minus the mean of its setting, with the number of runs and standard deviation (SD) of each setting. The model and data seeds change together. Dots are moved sideways only so they don't overlap."
%}

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_full_curves_settings.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=8
    alt="Grid of loss curves with one column per setting: default, learning rate 0.009, batch size 16, depth 6 and twice the tokens. Training loss is noisiest at batch size 16. In the bottom row, zoomed in on the last 5% of training, the runs at learning rate 0.009 are the most spread out."
    caption="Loss curves of every run, with one column per setting. Top: training loss at every step (light) and its average between validations (dark). Middle: validation loss. Bottom: validation loss zoomed in on the last 5% of training, with one shade per run. The top two rows have log loss axes. Each zoomed panel is centered on its own losses, but all of them span the same range of loss."
%}

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_diff_settings.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=9
    alt="Grid of ten panels of loss minus the mean of the setting's runs over training, one column per setting, with training loss on top and validation loss below. The validation differences narrow during training, and stay widest at learning rate 0.009."
    caption="Each run's loss minus the mean of its setting's runs at the same step. Training loss (top) is averaged over the steps between validations. The vertical axis is linear within ±0.01 and logarithmic beyond."
%}

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variance_settings.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=10
    alt="Left: standard deviation of validation loss against share of training for five settings. Right: standard deviation of the final loss against its mean, with interval bars. The bars for settings with two or three runs are much longer than those with ten."
    caption="Left: standard deviation of validation loss across runs during training. Right: standard deviation of the final validation loss against its mean, with 95% intervals. The default and batch size 16 have nearly the same mean, so they are drawn 0.003 to either side of it."
%}

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variation_vs_final.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=11
    alt="Line plot of correlation with the final loss against share of training for the default and learning rate 0.009. Both start near zero, rise unevenly, and approach 1 by the end."
    caption="Correlation across ten seeds between the validation loss at each point in training and the final validation loss. The gray band is the 95% range for ten unrelated runs."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=11
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 3(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 3(a). Across ten seeds, how early in training does a run's validation loss tell you where it will finish relative to the others?
{: .block-warning }
