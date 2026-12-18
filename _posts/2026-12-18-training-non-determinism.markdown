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

{% include figure.liquid
    path="/assets/img/posts/one_token/p4a_one_token.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=1
    alt="Loss minus the control run's loss against training step, for a repeat of the control and for a run with one edited token. The repeat stays at zero. The edited run's training and validation losses move away from the control early and are still slightly off at the end."
    caption="Loss minus the control's at each validation, for an unedited repeat and for a run with one token edited at step 0. Training loss is averaged over the steps between validations."
%}

{% include figure.liquid
    path="/assets/img/posts/one_token/p4b_time_magnitude.webp"
    class="z-depth-1 w-100"
    zoomable=true
    num=2
    alt="Three log-log panels, one per edit time (0, 4,700 and 8,460 updates), showing the root mean square training loss gap to the control against updates since the edited batch, with one line per number of edited tokens."
    caption="Training loss gap between each edited run and the control, as a root mean square over bins of updates since the edited batch. One panel per edit time, one line per number of edited tokens."
%}
