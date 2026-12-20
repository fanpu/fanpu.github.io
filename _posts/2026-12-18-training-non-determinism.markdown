---
title: "Much Ado About One Token"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_3_tarn_valley.webp
cover_preview: mt_aspiring_3_tarn_valley_preview.webp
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

If we train the same model twice and change a single token in the training data, how
different do the two runs end up? This post makes very small edits to the training data
and tracks how the loss moves away from that of an unedited run.

Each run uses the default d8 recipe from the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), which trains on
600k sequences of 1,024 tokens for 9,375 steps. The seeds, data order, software and GPU type are
the same in every run, and PyTorch's deterministic algorithms are turned on. This way, any
difference in loss comes from the edit.

## Editing a single token

We start with the smallest edit, which is to replace one token. After the training data is
shuffled, the token at position 100 of the first sequence is overwritten with token ID 17.
That sequence is in the first batch and is only seen once, so the two runs train on the same data from
the second step onwards.

We compare the edited run against an unedited control. We also train the control a second
time with nothing changed, to check that the setup is deterministic.

{% include figure.liquid
    path="/assets/img/posts/one_token/p4a_one_token.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Loss minus the control run's loss against training step, for a repeat of the control and for a run with one edited token. The repeat stays at zero. The edited run's training and validation losses move away from the control early and are still slightly off at the end."
    caption="Loss minus the control's at each validation, for an unedited repeat and for a run with one token edited at step 0. Training loss is averaged over the steps between validations."
%}

## Varying the size and timing of the edit

Next, we vary how many tokens are replaced and when the edit happens. The edit replaces
1, 8 or 64 consecutive tokens in a single sequence. That sequence is in the first batch,
or in the batch right after 4,700 or 8,460 updates. The 8-token edit is only run on the first batch.
There is one run for each combination.

{% include figure.liquid
    path="/assets/img/posts/one_token/p4b_time_magnitude.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Three log-log panels, one per edit time (0, 4,700 and 8,460 updates), showing the root mean square training loss gap to the control against updates since the edited batch, with one line per number of edited tokens."
    caption="Training loss gap between each edited run and the control, as a root mean square over bins of updates since the edited batch. One panel per edit time, one line per number of edited tokens."
%}
