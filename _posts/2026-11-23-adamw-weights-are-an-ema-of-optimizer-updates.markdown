---
title: "AdamW Weights Are an EMA of Optimizer Updates"
layout: distill
tags: [machine-learning]
cover: copenhagen_canal_boats.webp
cover_preview: copenhagen_canal_boats_preview.webp
caption: Copenhagen, Denmark
class: post-template
author: fanpu
giscus_comments: true
description: "A quick derivation of how AdamW weights can be viewed as an EMA of past updates with memory length τ = 1/(ηλ)"
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

This is perhaps not surprising given the EMA-style updates for the momentum and
second-moment buffers, but here we analyze it formally.

Let $$\hat{m}_t, \hat{v}_t$$ be the bias-corrected momentum and second raw
moment estimates at timestep $$t$$. We have Adam's normalized step:

$$
u_t = \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
$$

The normalization by second moment statistics means that each coordinate in
$$u_t$$ has size around 1.

Our weight update with decoupled weight decay is:

$$
w_t = (1 - \eta \lambda) w_{t-1} - \eta u_t
$$

We can compare this update to the general form of the EMA of some sequence
$$q_t$$ over timescale $$\tau$$:

$$
\text{ema}_t = \left(1 - \frac{1}{\tau}\right) \text{ema}_{t-1} + \frac{1}{\tau} q_t
$$

We can recover the original by setting

$$
\frac{1}{\tau} = \eta \lambda, \qquad q_t = -\frac{1}{\lambda} u_t
$$

Let's try to unroll the recursion:

$$
\begin{align*}
w_t &= \left(1 - \frac{1}{\tau}\right) w_{t-1} + \frac{1}{\tau} q_t \\
&= \left(1 - \frac{1}{\tau}\right)^2 w_{t-2} + \frac{1}{\tau} \left( q_t + \left(1 - \frac{1}{\tau}\right) q_{t-1} \right) \\
&= \left(1 - \frac{1}{\tau}\right)^3 w_{t-3} + \frac{1}{\tau} \left( q_t + \left(1 - \frac{1}{\tau}\right) q_{t-1} + \left(1 - \frac{1}{\tau}\right)^2 q_{t-2} \right) \\
&\;\;\vdots \\
&= \left(1 - \frac{1}{\tau}\right)^t w_0 + \frac{1}{\tau} \sum_{k=0}^{t-1} \left(1 - \frac{1}{\tau}\right)^k q_{t-k}.
\end{align*}
$$

When $$t \gg \tau$$, the first term goes to zero:

$$
\left(1 - \frac{1}{\tau}\right)^t = \left(1 - \frac{1}{\tau}\right)^{\tau \frac{t}{\tau}} \approx e^{-\frac{t}{\tau}} \approx 0.
$$

For the second term, we can approximate for large $$\tau$$:

$$
\left(1 - \frac{1}{\tau}\right)^k \approx e^{-\frac{k}{\tau}},
$$

so

$$
w_t \approx \frac{1}{\tau} \sum_{k=0}^{t-1} e^{-\frac{k}{\tau}} q_{t-k},
$$

and we see that it is the weighted sum of previous updates with memory length of
$$\tau$$, where recall that $$\tau = \frac{1}{\eta \lambda}$$.

The inspiration for this post came from
[How to set AdamW's weight decay as you scale model and dataset size](https://arxiv.org/abs/2405.13698)
by Xi Wang and Laurence Aitchison.
