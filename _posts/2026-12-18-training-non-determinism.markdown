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
shuffled, the token at position 100 of the first sequence is overwritten with token ID 17,
which is the carriage return character in this tokenizer. The original token was `that`, so the text
changes from "I cannot agree that" to "I cannot agree" followed by a carriage return.
Nothing is added, deleted or shifted, and all other tokens stay the same.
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

{% comment %}
TODO(p4-results): PLACEHOLDER FIGURE. Replace when pasar jobs 1403, 1404 finish, then remove PLACEHOLDER
from the alt text and caption. Checklist: a1_basics/code/notes/p4_amplification.md in the course repo.
{% endcomment %}
{% include figure.liquid
    path="/assets/img/posts/one_token/p4a_edit_kinds.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="PLACEHOLDER figure. Loss minus the control's loss against training step, with training loss on the left and validation loss on the right, for runs that replace, delete or insert one token and for an unedited rerun."
    caption="PLACEHOLDER: the dashed lines are made up, because those runs have not finished. Loss minus the control's, for runs that replace, delete or insert one token in the first batch, and for an unedited rerun. Training loss is averaged over the steps between validations."
%}

## Varying the size and timing of the edit

Next, we vary how many tokens are replaced and when the edit happens. Each edit overwrites
1, 8 or 64 consecutive tokens, starting at position 100 of one sequence. Every overwritten
token becomes the same carriage return token as before. The edited sequence is the first one in its batch:

- **First batch:** 1, 8 or 64 tokens, starting at `that` in "I cannot agree that". The 1-token edit is the run from the previous section.
- **After 4,700 updates:** 1 or 64 tokens, starting at `ition` in "attrition".
- **After 8,460 updates:** 1 or 64 tokens, starting at `ise` in "advertisement".

There is one run for each combination.

{% include figure.liquid
    path="/assets/img/posts/one_token/p4b_time_magnitude.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=3
    alt="Three log-log panels, one per edit time (0, 4,700 and 8,460 updates), showing the root mean square training loss gap to the control against updates since the edited batch, with one line per number of edited tokens."
    caption="Training loss gap between each edited run and the control, as a root mean square over bins of updates since the edited batch. One panel per edit time, one line per number of edited tokens."
%}

{% comment %}
TODO(p4-results): PLACEHOLDER FIGURE. Replace when pasar jobs 1412, 1414 finish, then remove PLACEHOLDER
from the alt text and caption. Checklist: a1_basics/code/notes/p4_amplification.md in the course repo.
{% endcomment %}
{% include figure.liquid
    path="/assets/img/posts/one_token/p4b_edit_time.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=4
    alt="PLACEHOLDER figure. The control's training loss against step with five edit times marked, and the training loss gap to the control against updates since the edit for each edit time."
    caption="PLACEHOLDER: the dashed lines are made up, because those runs have not finished. Left: the control's training loss, with the step of each edit and the share of the total loss drop done by then. Right: training loss gap to the control after each edit, as a root mean square over bins of updates."
%}

{% comment %}
TODO(p4-results): PLACEHOLDER FIGURE. Replace when pasar jobs 1419 to 1422 finish, then remove PLACEHOLDER
from the alt text and caption. Checklist: a1_basics/code/notes/p4_amplification.md in the course repo.
{% endcomment %}
{% include figure.liquid
    path="/assets/img/posts/one_token/p4b_edit_size.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=5
    alt="PLACEHOLDER figure. Training loss gap to the control against updates since the edit, for edits of 1, 8 and 64 tokens and a whole swapped batch."
    caption="PLACEHOLDER: the dashed lines are made up, because those runs have not finished. Training loss gap to the control when the first batch has one random token replaced in 1, 8 or all 64 sequences, or has every sequence swapped for an unused one."
%}
