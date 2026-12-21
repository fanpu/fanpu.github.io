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

Weight decay shrinks the weights at every step, and Adam's updates tend to grow them. If training runs long enough at a constant learning rate, the two should balance, and the weights should settle at a fixed size. Can we predict what that size is?

Real training is too complicated to solve exactly, so we start with a toy model of AdamW in which the gradients are pure noise and there is nothing to learn. In the toy model, the root mean square (RMS) of the weights settles at

$$
r = \sqrt{\frac{\eta}{2\lambda}},
$$

where $$\eta$$ is the learning rate and $$\lambda$$ is the weight decay. The size of the gradients, the number of weights and the initialization do not appear. [Kosson et al. (2023)](https://arxiv.org/abs/2305.17212) derive this formula for gradients dominated by noise.

How much of this survives in small language models, whose gradients are certainly not pure noise? Quite a lot. Across six runs at a constant learning rate, with one seed each, the final weight RMS is 4% to 13% below the formula, with nothing fitted.

The size of the weights matters most for matrices whose output goes straight into a normalization layer, such as the query and key matrices in our model. Scaling such a matrix does not change the model's output, but it does change how far the same update turns the matrix. Weight decay then acts on the effective learning rate and not as a regularizer ([van Laarhoven, 2017](https://arxiv.org/abs/1706.05350)).

## The Toy Model

Here is the whole toy model, with all of its assumptions.

{% include theorem.md
  type="definition"
  name="Toy Model"
  statement="
  <p>The weights \( w_t \) are a vector with \( n \) entries, starting from a fixed \( w_0 \). At each step we draw a gradient \( g_t \) and update</p>
  $$ w_{t+1} = (1 - \eta\lambda)\, w_t - \eta\, u_t, \qquad u_t = \frac{g_t}{\sigma}. $$
  <ul>
  <li><b>(A1) Pure noise.</b> Every entry of every \( g_t \) is drawn independently from \( \mathcal{N}(0, \sigma^2) \), whatever the weights are.</li>
  <li><b>(A2) Known gradient size.</b> The optimizer divides by the true \( \sigma \).</li>
  <li><b>(A3) No momentum.</b> The update \( u_t \) uses only the current gradient.</li>
  <li><b>(A4) Constant settings.</b> The learning rate and the weight decay are the same at every step.</li>
  </ul>
  "
%}

We measure the size of the weights by their RMS, averaged over the random gradients:

$$
r_t^2 = \frac{1}{n}\, \mathbb{E} \lVert w_t \rVert^2.
$$

When $$n$$ is large, a single run stays very close to this average.

### What Have We Left Out?

Each assumption replaces something that real training does.

- **(A1)** Real gradients carry a signal, depend on the weights, and are correlated from one step to the next. We expect this assumption to matter most.
- **(A2)** Adam does not know $$\sigma$$. It uses a running estimate, which is noisy and lags when the size of the gradients changes.
- **(A3)** Our runs use $$\beta_1 = 0.9$$. We put momentum back below, and it barely changes the answer.
- **(A4)** Most training runs lower the learning rate over time. We start with runs that hold it constant after a short warmup, and come back to decaying learning rates later.

## Solving the Toy Model

### Why Don't the Weights Stay Where They Are?

Even when the gradients are pure noise, the weights follow a random walk. The updates have mean zero, but they do not cancel exactly, so the weights drift away from where they started. Weight decay pulls them back towards zero, and pulls harder the further they have drifted.

### How Much Do They Change in One Step?

The squared norm of the weights after one step is

$$
\lVert w_{t+1} \rVert^2 = (1 - \eta\lambda)^2 \lVert w_t \rVert^2 - 2\eta(1 - \eta\lambda)\, w_t \cdot u_t + \eta^2 \lVert u_t \rVert^2.
$$

Now we average over the gradients, one term at a time.

- The cross term averages to zero (A1, A3). The weights $$w_t$$ depend only on $$w_0$$ and on earlier gradients, so the new update is as likely to point along $$w_t$$ as against it.
- The last term averages to $$\eta^2 n$$ (A1, A2). Each entry of $$u_t$$ is a gradient entry divided by its own standard deviation, so it has variance 1. This is where the size of the gradients drops out.
- In the first term, $$(1 - \eta\lambda)^2 \approx 1 - 2\eta\lambda$$. This is our only approximation, and it is a good one because $$\eta\lambda$$ is small (0.0003 at learning rate 0.003 and weight decay 0.1).

Dividing by $$n$$ gives

$$
r_{t+1}^2 \approx r_t^2 - 2\eta\lambda\, r_t^2 + \eta^2. \tag{1}
$$

### Where Do They Settle?

The second term of Equation 1 is the shrinkage from weight decay, which is larger for larger weights. The third is the growth from the updates, which is constant (A4). Small weights therefore grow and large weights shrink, until the two terms cancel at

$$
2\eta\lambda\, r^2 = \eta^2 \quad\Longrightarrow\quad r = \sqrt{\frac{\eta}{2\lambda}}.
$$

At learning rate 0.003 and weight decay 0.1 this is $$\sqrt{0.003 / 0.2} \approx 0.122$$.

### How Long Does It Take?

Each step closes a fraction $$2\eta\lambda$$ of the gap between $$r_t^2$$ and its equilibrium, so the weights settle over about $$1 / (2\eta\lambda)$$ steps. At learning rate 0.003 that is 1,667 steps at weight decay 0.1 and 5,000 steps at 0.0333.

Without weight decay, only the growth term is left, so there is no equilibrium. Ignoring the initial size, the RMS after $$t$$ steps is $$\eta\sqrt{t}$$.

### What Happens With Momentum?

We now drop (A3) and keep the rest. The update becomes a running average of the normalized gradients,

$$
u_t = \beta_1 u_{t-1} + (1 - \beta_1)\, \frac{g_t}{\sigma}.
$$

This changes two of the terms above.

- The last term shrinks. Averaging independent gradients gives smaller updates, with RMS $$\sqrt{(1 - \beta_1)/(1 + \beta_1)}$$, or 0.23 at $$\beta_1 = 0.9$$.
- The cross term no longer averages to zero. Nearby updates share gradients, so they point in similar directions, and this makes the weights grow faster.

Which effect wins? Neither, because they almost cancel. A gradient enters the next update with weight $$1 - \beta_1$$, the one after with $$(1 - \beta_1)\beta_1$$, and so on, and these weights sum to 1. Each gradient still moves the weights by the same total amount, only spread over several steps.

This version can also be solved exactly. At $$\beta_1 = 0.9$$ and learning rate 0.003, momentum lowers the equilibrium RMS by 0.1% at weight decay 0.1 and by 1.3% at weight decay 0.9. We can therefore keep using Equation 1.

### What Should We See in Real Training?

1. **Equilibrium.** At a constant learning rate, the weight RMS settles at $$\sqrt{\eta / 2\lambda}$$, whatever the size of the gradients.
2. **Path.** On the way there, it follows Equation 1. With a changing learning rate, we use the value of $$\eta$$ at each step.
3. **Layers.** Nothing in the formula depends on the layer, so every matrix with weight decay should settle at the same size.
4. **No weight decay.** A matrix without weight decay keeps growing, as $$\eta\sqrt{t}$$.

If the runs agree, that supports these predictions. It does not show that (A1) and (A2) hold, since two wrong assumptions can cancel.

## Constant Learning Rate

We now leave the toy model and see how it does on real training. We train a transformer with 8 layers and width 512 (d8) on 614.4M tokens, which takes 9,375 steps, using AdamW with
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
decay 0.9 stays 13% below. Momentum is not the main reason, since it lowers the equilibrium by only 1.3% there. We look for the cause at the end of the post.

The gradients behave in the opposite way. The runs with the smallest weights have the largest gradients, so larger gradients do not
produce larger weights. For the query and key matrices there is a reason to expect this. The model normalizes queries and keys, so scaling
either matrix leaves the loss unchanged. For a fixed direction, the gradient must then be proportional to
one over the size of the weights. The product of gradient RMS and weight RMS stays between
$$1.21 \times 10^{-6}$$ and $$1.51 \times 10^{-6}$$ over the six runs, while the weight RMS varies by a factor of 5.

## Decaying Learning Rate

Most training runs lower the learning rate, which moves the equilibrium while the weights are still approaching it. This drops (A4). Equation 1 describes a single step, so it still applies, with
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

## How Far Are We From the Toy Model?

The formula could come out nearly right for the wrong reasons, so we also want to check the assumptions themselves. The first six runs satisfy (A4) after warmup, and we have already solved the toy model without (A3). That leaves (A1) and (A2).

### Do the Updates Grow the Weights as Fast as the Toy Model Says?

In Equation 1, the updates add $$\eta^2$$ to the mean squared weight at every step. We can measure what they add in a real run. Let $$u_t$$ now be the update that AdamW actually makes, with momentum. The formula for the squared norm after one step says that the updates add $$\eta^2$$ times

$$
\underbrace{\frac{1}{n} \lVert u_t \rVert^2}_{\text{size}} \; \underbrace{- \; \frac{2(1 - \eta\lambda)}{\eta} \cdot \frac{1}{n}\, w_t \cdot u_t}_{\text{alignment}}.
$$

The first part is the size of the update. The second is positive when the step $$-\eta u_t$$ points along the current weights. The toy model with momentum gives 0.05 for the size and 0.92 to 0.95 for the alignment. The alignment is the larger part because momentum makes each step continue the last few.

{% include figure.liquid
    path="/assets/img/posts/equilibrium_norm/p7_assumptions.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Stacked bars at four weight decays, with a line for the toy model just below or at 1 above each bar. The alignment part falls from 0.92 at weight decay 0.0333 to 0.89, 0.84 and 0.71 at 0.9. The size part stays between 0.04 and 0.05. The gap to the toy model is widest at weight decay 0.9."
    caption="What one update adds to the mean squared weight, in units of LR², split into the two parts above. Attention and MLP weights at the last step of the four runs at LR 0.003. The black lines are the toy model with momentum. One step of one seed."
%}

The updates grow the weights more slowly than the toy model says, and almost all of the difference is in the alignment. The difference is also larger at higher weight decay. At weight decay 0.9 the two parts add up to 0.75, where the toy model gives 0.98.

This is the 13% gap seen from another side. At equilibrium, weight decay removes exactly what the updates add, so the weights settle at $$\sqrt{0.75} \approx 0.87$$ of the formula. The split tells us which part falls short, but not yet why.

### Is It Because Adam Has to Estimate the Gradient Size?

This would be a failure of (A2). Adam divides by a running estimate of the gradient size, and with $$\beta_2 = 0.95$$ that estimate averages over only about 20 steps. It also includes the current gradient, so an unusually large gradient is divided by an unusually large estimate.

We can test this without training anything, by simulating the toy model with Adam's estimate in place of $$\sigma$$ and with $$\beta_1 = 0.9$$. The weights then settle 1.3% below the formula at weight decay 0.1 and 2.1% below at 0.9. If we draw the gradients from a distribution with heavier tails (Student's t with 5 degrees of freedom), the gaps become 2.7% and 3.4%.

So (A2) and (A3) together could explain a good part of the 4% gap at weight decay 0.1, but only a small part of the 13% gap at 0.9.

### Are the Gradients Really Independent?

What remains at weight decay 0.9 points to (A1). If each gradient tended to undo part of the earlier updates, the updates would line up less with the weights, which is what we see. This is our best guess and we have not tested it directly. That would take the gradients of many consecutive steps, and we only have the state at the end of each run.

### Does the Toy Model Know When Training Breaks?

It does not, because it has no loss. We varied $$\beta_1$$ in d8 runs with linear learning rate decay and weight decay 0.1, where the toy model predicts a final weight RMS of 0.084. For $$\beta_1$$ from 0 to 0.95, the final RMS is between 0.080 and 0.085, so momentum matters as little as the toy model says. At $$\beta_1 = 0.99$$ training broke down. The loss ended at 5.17, against 2.93 at $$\beta_1 = 0.9$$, and the weight RMS reached 1.2.

Every setting in this post was run with one seed, and the split in Figure 5 comes from a single step of each run.
