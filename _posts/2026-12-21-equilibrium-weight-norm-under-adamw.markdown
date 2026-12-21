---
title: "Equilibrium Weight Norm Under AdamW"
published: false
layout: distill
tags: [machine-learning]
cover: lake_wakatipu_sunset_orange.webp
cover_preview: lake_wakatipu_sunset_orange_preview.webp
caption: Lake Wakatipu, Otago, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

Weight decay shrinks the weights at every step, and Adam's updates grow them. If training runs long enough at a constant
learning rate, the two should balance, and the weights should settle at a fixed size. For AdamW that size has a simple
formula. The root mean square (RMS) of the weights is

$$
r = \sqrt{\frac{\eta}{2\lambda}},
$$

where $$\eta$$ is the learning rate and $$\lambda$$ is the weight decay. It does not depend on the size of the gradients, the
width of the model or the initialization. [Kosson et al. (2023)](https://arxiv.org/abs/2305.17212) derive it for gradients
dominated by noise.

This post derives the formula and compares it with small language models. Across six runs, the final weight RMS is 4% to 13%
below it, with nothing fitted.

The size of the weights matters most for matrices whose output goes straight into a normalization layer, such as the query and key
matrices in our model. Scaling such a matrix does not change the model's output, but it does change how far the same update turns the matrix. Weight decay then acts on the effective learning rate and
not as a regularizer ([van Laarhoven, 2017](https://arxiv.org/abs/1706.05350)).

## Derivation

Take one AdamW step on a weight matrix, flattened into a vector $$w_t$$ with $$n$$ entries,

$$
w_{t+1} = (1 - \eta\lambda)\, w_t - \eta\, u_t,
$$

where $$u_t$$ is Adam's update before it is multiplied by the learning rate. Its squared norm is

$$
\lVert w_{t+1} \rVert^2 = (1 - \eta\lambda)^2 \lVert w_t \rVert^2 - 2\eta(1 - \eta\lambda)\, w_t \cdot u_t + \eta^2 \lVert u_t \rVert^2.
$$

Start with Adam without momentum ($$\beta_1 = 0$$), and make two assumptions.

1. Each gradient is pure noise: it is independent of the earlier ones, and each entry is equally likely to be positive or negative. The
   weights $$w_t$$ depend only on the initialization and on earlier gradients, so the new update $$u_t$$ is as likely to point along
   $$w_t$$ as against it, and $$w_t \cdot u_t$$ has mean zero.
2. The entries of $$u_t$$ have RMS 1, so $$\lVert u_t \rVert^2 = n$$. Adam divides each gradient entry by a running estimate of
   its size, which is why the size of the gradient drops out.

Under these assumptions the weights follow a random walk. The updates have mean zero, but they do not cancel exactly, so the weights
drift away from where they started. Weight decay pulls them back towards zero.

Let $$r_t = \lVert w_t \rVert / \sqrt{n}$$ be the RMS of the weights. Since $$\eta\lambda$$ is small (0.0003 at learning rate
0.003 and weight decay 0.1), $$(1 - \eta\lambda)^2 \approx 1 - 2\eta\lambda$$. Dividing by $$n$$ and averaging over the gradients gives

$$
r_{t+1}^2 \approx r_t^2 - 2\eta\lambda\, r_t^2 + \eta^2. \tag{1}
$$

The second term is the shrinkage from weight decay, which is larger for larger weights. The third is the growth from the
updates, which is constant. Small weights therefore grow and large weights shrink, until the two terms cancel at

$$
2\eta\lambda\, r^2 = \eta^2 \quad\Longrightarrow\quad r = \sqrt{\frac{\eta}{2\lambda}}.
$$

At learning rate 0.003 and weight decay 0.1 this is $$\sqrt{0.003 / 0.2} \approx 0.122$$.

**How long it takes.** Equation 1 closes the gap between $$r_t^2$$ and its equilibrium by a fraction $$2\eta\lambda$$ at each step, so
the weights settle over about $$1 / (2\eta\lambda)$$ steps. That is 1,667 steps at weight decay 0.1 and 5,000 steps at 0.0333,
both at learning rate 0.003.

**Without weight decay.** Only the growth term is left, so there is no equilibrium. Ignoring the initial size, the RMS after $$t$$
steps is $$\eta\sqrt{t}$$.

**With momentum.** Momentum breaks the argument in two places. Averaging independent gradients makes each update smaller, with RMS
$$\sqrt{(1 - \beta_1)/(1 + \beta_1)}$$, or 0.23 at $$\beta_1 = 0.9$$. It also makes nearby updates point in similar directions, so
$$w_t \cdot u_t$$ is no longer zero on average. The two effects cancel. A gradient enters the next update with weight $$1 - \beta_1$$, the one after with
$$(1 - \beta_1)\beta_1$$, and so on, and these weights sum to 1. Each gradient still moves the weights by the same total amount, only
spread over several steps. Provided the weights change slowly compared with that spread, the equilibrium stays the same.

## Constant Learning Rate

We train a transformer with 8 layers and width 512 (d8) on 614.4M tokens, which takes 9,375 steps, using AdamW with
$$\beta_1 = 0.9$$ and $$\beta_2 = 0.95$$. Six runs hold the learning rate constant after a short warmup. Four of them vary the weight decay at learning
rate 0.003, and two lower the learning rate at weight decay 0.1.

{% include figure.liquid
    path="/assets/img/posts/equilibrium_norm/p7_equilibrium.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Four panels from d8 runs at a constant learning rate. Weight size levels off at a lower value for higher weight decay, from 0.186 at weight decay 0.0333 to 0.035 at 0.9. Dashed predicted curves follow the same path, slightly above the measured ones. Final weight size follows the square root of learning rate over twice the weight decay, slightly below the line. Gradient size is larger for higher weight decay. For query and key matrices, gradient size falls in proportion to one over weight size."
    caption="d8 runs at a constant learning rate (LR). Left: root mean square (RMS) of the attention and MLP weights, and of their gradients before clipping, at LR 0.003 and four weight decays (WD). The dashed curves step Equation 1 forward from the initial weight RMS. Top right: final weight RMS of six runs. The dashed line is the predicted equilibrium. Neither prediction is fitted. Bottom right: the query and key matrices only. Their dashed line has the slope of 1 / weight RMS, with its height fitted. Final values average the last 10 logged points, taken every 100 steps. One seed."
%}

The weights level off in the order the formula predicts. The final weight RMS is 4% to 13% below $$\sqrt{\eta / 2\lambda}$$.

Some of that gap is time. At weight decay 0.0333 the weights are still growing at the end. Stepping Equation 1 forward for the same number
of steps, shown by the dashed curves, accounts for this. Five of the six runs then end 4% to 6% below the prediction. The run at weight
decay 0.9 stays 13% below, and we do not know why.

The gradients behave in the opposite way. The runs with the smallest weights have the largest gradients, so larger gradients do not
produce larger weights. For the query and key matrices there is a reason to expect this. The model normalizes queries and keys, so scaling
either matrix leaves the loss unchanged. For a fixed direction, the gradient must then be proportional to
one over the size of the weights. The product of gradient RMS and weight RMS stays between
$$1.21 \times 10^{-6}$$ and $$1.51 \times 10^{-6}$$ over the six runs, while the weight RMS varies by a factor of 5.

## Decaying Learning Rate

Most training runs lower the learning rate, which moves the equilibrium while the weights are still approaching it. Equation 1 still applies, with
$$\eta$$ replaced by the learning rate at each step.

{% include figure.liquid
    path="/assets/img/posts/equilibrium_norm/p7_decay.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Weight size and gradient size during training for five weight decays under linear learning rate decay. At weight decay 0.1 and 0.3 the weights grow, peak and then shrink. At 0.9 they shrink throughout most of training. At 0.0111 they grow until late in training. Dashed predicted curves follow the same path, slightly above the measured ones. Gradients are larger for higher weight decay and rise as the weights shrink."
    caption="The same two quantities for d8 runs whose LR decays linearly from 0.003 to 0, at five weight decays. The dashed curves step Equation 1 forward with the decaying LR. Values are logged every 100 steps and are not smoothed. One seed."
%}

The dashed curves follow the measured ones closely. At weight decay 0.1 and 0.3 the weights grow, peak and then shrink, because the equilibrium falls
below their current size. At 0.0111 the weights respond too slowly to shrink by much. The final weight RMS is 2% to 5% below the prediction in
all five runs. The gap is larger early in training, up to 15%.

## Layer Types

So far we have pooled the attention and MLP matrices. The formula has no term that depends on the layer, so each type
should settle at the same size on its own.

{% include figure.liquid
    path="/assets/img/posts/equilibrium_norm/p7_groups_weight.webp"
    class="z-depth-1"
    zoomable=true
    num=3
    alt="Weight size during training for five layer types, at four weight decays, and a summary panel. Query and key, value and output projection, MLP and output layer weights end at a lower value for higher weight decay. Embedding weights keep growing, to about 0.27 at weight decays 0.0333, 0.1 and 0.3 and to about 0.3 at 0.9. In the summary panel the first four types lie slightly below the predicted line."
    caption="Weight RMS by layer type, for the runs in Figure 1. The first five panels are at LR 0.003. The embedding has no weight decay in this code, so the labels in its panel give the weight decay of the other layers. Bottom right: final weight RMS of all six runs for the four types that have weight decay, with the same predicted line as in Figure 1. One seed."
%}

The query and key matrices, the value and output projections, the MLP and the output layer all end 4% to 17% below
$$\sqrt{\eta / 2\lambda}$$. The output layer could have been different, because no
normalization follows it and its scale changes the loss, but it fits about as well as the others.

The embedding is the exception, because this code gives it no weight decay. It keeps growing, as the case without weight decay
predicts. At learning rate 0.003, $$\eta\sqrt{t}$$ gives 0.29 after 9,375 steps. The measured RMS is 0.27 at the three lower weight decays and 0.29 at 0.9.

{% include figure.liquid
    path="/assets/img/posts/equilibrium_norm/p7_groups_gradient.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Gradient size during training for five layer types, at four weight decays, and a summary panel. In every type gradients end larger at higher weight decay. In the summary panel gradients are larger where weights are smaller, and at a given weight size they are largest in the output layer, then the value and output projections."
    caption="Gradient RMS before clipping by layer type, for the same runs. The vertical ranges differ between panels. Bottom right: final gradient RMS against final weight RMS for all six runs. One seed."
%}

Smaller weights tend to come with larger gradients in every layer type that has weight decay, including those without query and key normalization.

## What We Did Not Check

We did not log Adam's updates, so the two assumptions are tested only through the weight sizes they predict. Real gradients are not independent
between steps, and Adam's running estimate lags when they change size. Either could cause the remaining gap. Logging the size of each
update and its angle to the weights would test both assumptions directly. Each setting was also run with one seed.
