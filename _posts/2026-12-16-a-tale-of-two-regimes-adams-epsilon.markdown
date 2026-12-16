---
title: "A Tale of Two Regimes: Adam's ε"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_1_valley_flats.webp
cover_preview: mt_aspiring_1_valley_flats_preview.webp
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

Let $$\hat{m}$$ and $$\hat{v}$$ be the bias-corrected momentum and second moment of
one coordinate, and $$\eta$$ the learning rate. Adam's step for that coordinate
is

$$
\Delta \theta = -\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}.
$$

## Only $$\varepsilon$$ sees the gradient scale

Suppose we scale all gradients by some $$c > 0$$. Then $$\hat{m}$$ becomes
$$c \hat{m}$$ and $$\hat{v}$$ becomes $$c^2 \hat{v}$$, so the step becomes

$$
-\eta \frac{c \hat{m}}{c \sqrt{\hat{v}} + \varepsilon}
= -\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \frac{\varepsilon}{c}}.
$$

This is the same step we would get with the original gradients and
$$\varepsilon / c$$ in place of $$\varepsilon$$. So the size of the gradients
only matters through $$\varepsilon$$.

## The two regimes

Factor the step as

$$
-\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}
= -\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{1}{1 + \frac{\varepsilon}{\sqrt{\hat{v}}}}.
$$

If the gradients of a coordinate keep the same sign, the first factor
$$\hat{m} / \sqrt{\hat{v}}$$ becomes $$\pm 1$$. The scale of the update is then

$$
\frac{1}{1 + r}, \qquad r = \frac{\varepsilon}{\sqrt{\hat{v}}}.
$$

So $$r$$ measures $$\varepsilon$$ against the coordinate's typical gradient size
$$\sqrt{\hat{v}}$$, and which side of 1 it falls on decides how Adam behaves.

**Case 1: $$\varepsilon \ll \sqrt{\hat{v}}$$, so $$r \ll 1$$.** Then
$$\varepsilon$$ has no influence, and the step has size about $$\eta$$ in the
gradient direction. This is close to sign descent.

**Case 2: $$\varepsilon \gg \sqrt{\hat{v}}$$, so $$r$$ is large.** Then
$$1 + r \approx r$$, and the step becomes

$$
-\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{1}{1 + \frac{\varepsilon}{\sqrt{\hat{v}}}}
\approx -\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{\sqrt{\hat{v}}}{\varepsilon}
= -\eta \frac{\hat{m}}{\varepsilon},
$$

which is plain momentum SGD with learning rate $$\eta / \varepsilon$$.
