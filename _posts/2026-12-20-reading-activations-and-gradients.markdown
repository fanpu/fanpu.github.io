---
title: "Reading Activations and Gradients"
published: false
layout: distill
tags: [machine-learning]
cover: mt_aspiring_6_boulder_valley.webp
cover_preview: mt_aspiring_6_boulder_valley_preview.webp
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

In [Reading Loss Curves](/blog/2026/reading-loss-curves/), we looked at what the loss can tell us about a
training run. The loss is a single number for the whole model, so it can tell us that something went wrong,
but not where. In this post, we look inside the model at three quantities:

- **Activations:** the output of each module, which show what happens in the forward pass
- **Gradients:** the gradient of the loss with respect to each weight, which show what happens in the backward pass
- **Parameters:** the weights themselves, which show the accumulated effect of all the updates so far

Each of these has far too many entries to look at directly, so we summarize it by its root mean square (RMS),
$\sqrt{\frac{1}{n}\sum_i x_i^2}$, which is the typical magnitude of an entry. We log the RMS for every module once every 100
steps. Gradients are measured before clipping.

As before, each run uses the default d8 recipe from the
[hyperparameter tuning post](/blog/2026/notes-on-hyperparameter-tuning/), with one hyperparameter changed at a time.

## What Does a Normal Run Look Like?

To notice when something is off, we first need to know what normal looks like. We take the default d8 run and
look at the start, middle and end of training. At each point, we compare the model's 8 layers, and the
attention and MLP blocks within each layer.

## How Do Hyperparameters Change the Internals?

Next, we go back to the runs from the loss curves post, which change the learning rate, batch size, learning rate
schedule and momentum, and ask how each one changes the gradients and activations.

### Learning rate

### Batch size

A larger batch averages the gradient over more sequences, which cancels out some of its noise. The gradient RMS can
therefore shrink with batch size even if the training itself is no different.

### Learning rate schedule

### Momentum

### A run that went wrong

With $\beta_1=0.99$, the loss jumped several times and never recovered from the largest jump. We compare it against the default
$\beta_1=0.9$. Do the gradients or activations show a problem before the loss does?

## Can We Control Them?

So far we have only observed these quantities. If we understand what sets them, we should also be able to
make them larger or smaller on purpose, either throughout training or only at the start or end.
