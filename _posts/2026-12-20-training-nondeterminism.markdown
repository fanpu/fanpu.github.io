---
title: "Training Nondeterminism"
published: false
layout: distill
code_theme: slate
tags: [machine-learning]
cover: mt_aspiring_4_lakeside_trail.webp
cover_preview: mt_aspiring_4_lakeside_trail_preview.webp
caption: Mount Aspiring National Park, South Island, New Zealand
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

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_variation.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=1
    alt="Two dot plots of final validation loss with one dot per run. Left: runs grouped by what differs between them. Varying all three sources, only the model seed, only the data seed or only the hardware each scatters the loss by a few thousandths, and the two deterministic runs are level. Right: runs grouped by setting, as loss minus the mean of the setting. The spread is widest at learning rate 0.009."
    caption="Final validation loss of repeated d8 runs, one dot per run. Left: default settings, grouped by what differs between the runs. The star is the default run, which shares its other seeds with the runs in those groups. Right: loss minus the mean of each setting, with the model and data seeds varied together."
%}

{% include figure.liquid
    path="/assets/img/posts/nondeterminism/p3_curves.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Left: validation loss minus the mean of ten runs against training tokens, with the runs that end highest and lowest highlighted. Right: standard deviation across the ten runs against training tokens on log axes, for training and validation loss. Both fall from above 0.01 early in training to below 0.005 at the end."
    caption="Loss during training for ten default d8 runs with different model and data seeds. Left: validation loss minus the mean of the ten runs. Right: standard deviation across the ten runs. Training loss is averaged over the steps between validations."
%}
