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

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6a_activations.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Activation RMS against layer at steps 0, 100, 4,700 and 9,300 of the default run, in five panels: attention input, attention output, MLP input, MLP output and the residual stream. The residual stream grows with depth at all four steps, and it is highest at step 4,700."
    caption="Activation RMS in each of the 8 layers of the default run, at the first batch (step 0), step 100, the middle of training (step 4,700) and the last logged step (9,300 of 9,375). The inputs are measured after the RMSNorm in front of each block, and the outputs before they are added to the residual stream. Each value is over one training batch. All panels cover the same logarithmic range. One seed."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=1
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(a), a normal run. In a default d8 run, how does the activation RMS change over training and across the 8 layers, for the block inputs, the block outputs and the residual stream?
{: .block-warning }

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6a_weights.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Gradient RMS and parameter RMS against layer at the same four steps, for attention and for the MLP. At step 0 the gradients are largest in the first layer and fall with depth. Parameters are nearly flat across layers at steps 0 and 100, and larger at steps 4,700 and 9,300."
    caption="Gradient and parameter RMS in each layer of the same run, at the same steps. Each value is over all the weight matrices of the block: the query, key, value and output projections for attention, and the gate, up and down projections for the MLP. Gradients are measured before clipping and are multiplied by 100,000 on the axis. All vertical axes are logarithmic. One seed."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=2
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(a), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(a), a normal run. In the same run, how do the gradient RMS and parameter RMS of each block change over training and across layers?
{: .block-warning }

**Activations grow with depth.** Each layer adds its output to the residual stream, the running sum that carries
information through the model. Near the end of training, its RMS grows from 4.5 after layer 1 to 24 after layer 8. The
RMSNorm in front of each block undoes most of this growth, so the block inputs stay between about 0.26 and 1.5 throughout.

**Gradients even out across layers.** At step 0, they are 3 times larger in the first layer than in the last for attention,
and 6.5 times larger for the MLP. By the middle of training, all the layers are within a factor of 2 of each other. Over the
whole model, the gradient RMS falls about 40 times in the first 100 steps. The step 0 gradient is the only logged one large
enough to be clipped.

**Activations and weights peak partway through.** The last layer's output peaks at 47 around step 2,300, and the weights peak
around step 4,000. Both then shrink as the learning rate decays.

## How Do Hyperparameters Change the Internals?

Next, we go back to the runs from the loss curves post, which change the learning rate, batch size, learning rate
schedule and momentum, and ask how each one changes the gradients and activations.

### Learning rate

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6b_lr.webp"
    class="z-depth-1"
    zoomable=true
    num=3
    alt="Gradient RMS and activation RMS against training tokens at five learning rates. After the first few samples, higher learning rates mostly have lower gradient RMS, and they have higher activation RMS. The activation RMS at 0.027 starts above 7,000 and ends near 80."
    caption="Gradients and activations during training at five learning rates. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. Both are logged every 100 steps and drawn unsmoothed, with a marker at every sample. Both vertical axes are logarithmic. The gradient at step 0, 0.0027 at every learning rate, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=3
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(b), learning rate. How do gradient RMS and activation RMS during training change as the peak learning rate goes up?
{: .block-warning }

A higher learning rate ends with larger activations and smaller gradients. From the lowest learning rate to
the highest, the final activation RMS grows from 4.9 to 79, while the gradient RMS over the last 10% of training falls from
$7.0 \times 10^{-5}$ to $1.4 \times 10^{-5}$. So a small gradient does not mean that the weights are barely moving, because the
learning rate also sets the size of each update.

A large activation early on doesn't mean that the run will fail either. At a learning rate of 0.027, the activation RMS
reached 7,700 at step 100 and then came back down.

### Batch size

A larger batch averages the gradient over more sequences, which cancels out some of its noise. The gradient RMS can
therefore shrink with batch size even if the training itself is no different.

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6b_batch.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Gradient RMS and activation RMS against training tokens at five batch sizes. At the end, gradient RMS is highest at batch size 16 and lowest at 256. Activation RMS peaks highest at batch size 16, which ends the lowest."
    caption="Gradients and activations during training at five batch sizes. A larger batch takes fewer steps over the same tokens, so it has fewer samples. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. Both are logged every 100 steps and drawn unsmoothed, with a marker at every sample. Both vertical axes are logarithmic. The gradient at step 0, which falls from 0.0036 at batch size 16 to 0.0024 at 256, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=4
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(b), batch size. How do gradient RMS and activation RMS during training change with batch size, at the same number of tokens?
{: .block-warning }

Late in training, the gradients do shrink with batch size. From batch size 16 to 256, the gradient RMS falls 4.2 times. If the
gradient were pure noise, averaging over 16 times more sequences would shrink it by $\sqrt{16}=4$. The match may be partly a
coincidence, since these runs also take different numbers of steps and end up with different weights. The order is also different
early on, when batch size 256 has the largest gradients for a while.

The activations have no such simple order. Smaller batches reach a higher peak, but batch size 16 ends the lowest.

The spikes probably come from the data. Batch sizes 16 and 32 both spike at about 397 million tokens, where they are reading the
same sequences. At batch size 64, runs with different learning rates and schedules also spike together, at about 184 million tokens.

### Learning rate schedule

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6b_schedule.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Gradient RMS and activation RMS against training tokens under five learning rate schedules. The activation RMS ends highest with no decay and lowest with linear decay. Linear decay ends with the highest gradient RMS."
    caption="Gradients and activations during training under five learning rate schedules, all with the same peak learning rate and warmup. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. Both are logged every 100 steps and drawn unsmoothed, with a marker at every sample. Both vertical axes are logarithmic. The gradient at step 0, 0.0027 under every schedule, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=5
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(b), learning rate schedule. With the same peak learning rate and warmup, how do gradient RMS and activation RMS differ between schedules, and when in training?
{: .block-warning }

Activations fall when the learning rate decays. With no decay, the activation RMS ends at 53, compared to 24 with linear decay. The
run that decays over the last 50% of training follows the run with no decay until about halfway, then drops away from
it. The gradients change much less, and differ by at most 1.3 times at the end.

### Momentum

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6b_beta1.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Gradient RMS and activation RMS against training tokens at five values of beta1 from 0 to 0.95. The gradient lines mostly overlap after the first 200 million tokens. The activation RMS is highest at beta1 0, and the other four lines end close together."
    caption="Gradients and activations during training at five values of $\beta_1$. A sixth value, 0.99, is in the next section. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. Both are logged every 100 steps and drawn unsmoothed, with a marker at every sample. Both vertical axes are logarithmic. The gradient at step 0, 0.0029 at every value, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=6
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(b), $\beta_1$. How do gradient RMS and activation RMS during training change across five values of $\beta_1$ up to 0.95?
{: .block-warning }

Between 0.5 and 0.95, $\beta_1$ makes little difference after the first 1,000 steps or so (about 66 million tokens). Without momentum
($\beta_1=0$), the activations are larger throughout. They peak early at 129, and end at 33 compared to 24 for the default.

### A run that went wrong

With $\beta_1=0.99$, the loss jumped several times and never recovered from the largest jump. We compare it against the default
$\beta_1=0.9$. Do the gradients or activations show a problem before the loss does?

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6b_beta1_0.99.webp"
    class="z-depth-1"
    zoomable=true
    num=7
    alt="Training loss, gradient RMS and activation RMS for beta1 0.9 and 0.99, in two columns. At 0.9 all three are smooth. At 0.99 the loss jumps several times, the gradient RMS spikes above the clipping threshold, and the activation RMS climbs to over ten million."
    caption="Training loss, gradient RMS and activation RMS at $\beta_1$ 0.9 and 0.99. Training loss is the raw value at every step. Gradient RMS is over all the gradients in the model, before clipping, and activation RMS is of the residual stream after the last layer. Both are logged every 100 steps (6.6 million tokens), with a marker at every sample, so the order of events between two markers cannot be read from this figure. The horizontal line is the gradient RMS at which the gradient norm is 1 and clipping starts. All vertical axes are logarithmic. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=7
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(b), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(b), $\beta_1$ 0.99. How do the gradient RMS and activation RMS of a run at $\beta_1$ 0.99 compare with $\beta_1$ 0.9 over training, and how do they relate to its training loss?
{: .block-warning }

Sometimes. The first jump had a clear warning. Between steps 1,400 and 1,500, the last layer's activation RMS
went from 587 to 7,700, while the loss stayed flat until about step 1,610. Looking at each layer separately, we can trace the growth to
the MLP in layer 3, whose output grew about 15 times. The loss alone could not have told us that.

The later jumps were harder to predict. Two of the four had no warning in the last sample before the loss rose, one was unclear, and one had a
warning only about 10 steps ahead. There was also a false alarm around steps 2,800 to 2,900, when the gradients spiked and layer 4's
activations grew about 22 times without a jump in the loss. Since we only log every 100 steps, we could have missed
shorter warnings.

The run also looked unhealthy long before its first jump. By step 200, its activations were already 23 to 36 times larger than
the default's, depending on the layer. The loss was worse by then too, at about 5.0 compared to 4.3.

## Can We Control Them?

So far we have only observed these quantities. If we understand what sets them, we should also be able to
make them larger or smaller on purpose, either throughout training or only at the start or end.

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6c_wd.webp"
    class="z-depth-1"
    zoomable=true
    num=8
    alt="Gradient, activation and parameter RMS against training tokens at five weight decays from 0.0111 to 0.9. Higher weight decay gives lower activation and parameter RMS, and higher gradient RMS after the first samples."
    caption="Gradients, activations and parameters during training at five weight decays. Parameter RMS is over all the weights in the model. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. All three are logged every 100 steps and drawn unsmoothed, with a marker at every sample. All vertical axes are logarithmic. The gradient at step 0, 0.0027 at every weight decay, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=8
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(c), weight decay. Which way does more weight decay move the gradient, activation and parameter RMS? Is the effect uniform over training, or only early or late?
{: .block-warning }

**Throughout training, we can use weight decay.** Raising it from 0.0111 to 0.9 makes the final weights 3 times smaller and the
final activations about 100 times smaller, and makes the late gradients 6 times larger. It needs some time to take effect, so the
activations are still similar at step 100. The learning rate also moves all three, and does so from early on.

The gradients move in the opposite direction to the weights in both cases. A likely reason is normalization. If
a weight matrix feeds into a normalization layer, doubling the weights leaves the output unchanged and halves the gradient. We
haven't tested whether this explains the whole effect.

{% comment %} Held until Fan Pu gives his prediction. To restore, delete these comment tags and the placeholder and note below.
{% include figure.liquid
    path="/assets/img/posts/activations_gradients/p6c_warmup.webp"
    class="z-depth-1"
    zoomable=true
    num=9
    alt="Gradient RMS and activation RMS against training tokens at five warmup lengths from 0.111% to 9% of training. The lines are far apart at the start and come together later."
    caption="Gradients and activations during training at five warmup lengths, given as a share of training. Gradient RMS is over all the gradients in the model, before clipping, and is multiplied by 100,000 on the axis. Activation RMS is of the residual stream after the last layer, on one training batch. Both are logged every 100 steps and drawn unsmoothed, with a marker at every sample. Both vertical axes are logarithmic. The gradient at step 0, 0.0027 at every warmup length, is left out. One seed per setting."
%}
{% endcomment %}

{% include figure.liquid
    path="/assets/img/posts/prediction_placeholder.webp"
    class="z-depth-1 w-75"
    num=9
    alt="Gray placeholder panel that reads: Figure held until Fan Pu gives his prediction."
    caption="Placeholder for a figure from A1 Problem 6(c), held until Fan Pu gives his prediction."
%}

> **Prediction needed.** A1 Problem 6(c), warmup. Which way does a longer warmup move the gradient and activation RMS? Is the effect uniform over training, or only early or late?
{: .block-warning }

**Only at the start, we can use warmup.** At step 100, the activation RMS is 246 with the shortest warmup and 5 with the longest. By the
end of training, all five are within 8% of each other. The gradients go the other way at step 100, and are 5.6 times larger with the longest warmup.

**Only at the end, we can use the schedule.** As we saw in Figure 5, delaying the decay leaves the activations unchanged until the
decay starts. This works less well for the gradients, which barely respond to the schedule.

All of these hyperparameters can change the loss as well. We have shown that we can move these statistics, but not that moving them is
what makes training better or worse.
