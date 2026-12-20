---
title: "How Far Do Weights Move From Initialization?"
published: false
layout: distill
tags: [machine-learning]
cover: glenorchy_sheep_pasture.webp
cover_preview: glenorchy_sheep_pasture_preview.webp
caption: Glenorchy, Otago, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: ""
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

## How We Measure Change

We compare each trained model with its own initialization. The initialization depends only on the model
seed, so we rebuild it from the seed and load the final weights from the saved checkpoint. The models are d4 to d9
from the [scaling laws post](/blog/2026/scaling-laws-with-limited-compute/), trained with weight decay 0, because
weight decay would move the weights even without any gradient.

Below, $$W_0$$ is an initial weight matrix and $$W_T$$ is the same matrix after training.

**L2 norm.** We take the distance moved and divide it by the initial norm,

$$
\frac{\lVert W_T - W_0 \rVert_F}{\lVert W_0 \rVert_F},
$$

where $$\lVert W \rVert_F$$ is the square root of the sum of squared entries. A value of 1 means that the weights moved
as far as their initial size. We pool all the attention and MLP matrices of a model, and leave out the embeddings, the
output layer and the RMSNorm gains.

**Spectral norm.** This is the same ratio with the largest singular value in place of $$\lVert \cdot \rVert_F$$. It measures
the change along the single most affected direction. We compute it for each attention and MLP matrix, then average over
the matrices.

**Activation similarity.** We run the initial and the trained model on the same 16 validation sequences (16,384 tokens) and
record the residual stream after each block. This gives two matrices per block, $$X$$ and $$Y$$, with one row per token and
one column per hidden dimension. After subtracting each column's mean, their linear centered kernel alignment
(CKA, [Kornblith et al., 2019](https://arxiv.org/abs/1905.00414)) is

$$
\frac{\lVert Y^\top X \rVert_F^2}{\lVert X^\top X \rVert_F \, \lVert Y^\top Y \rVert_F}.
$$

It is 1 when the two sets of activations match up to a rotation and a rescaling, and 0 when they are linearly unrelated. We
average it over the blocks.

**Kernel similarity.** The neural tangent kernel compares two inputs by the gradients they produce. We take 64
validation sequences and pick one random position in each. The output $$f(x_i)$$ is the logit of the correct next token minus the
mean logit, and the kernel is the 64 by 64 matrix

$$
K_{ij} = \nabla_\theta f(x_i) \cdot \nabla_\theta f(x_j),
$$

where $$\theta$$ is all the parameters. We compute $$K$$ at initialization and after training, flatten both, and report the
cosine between them. A lazy model keeps its kernel, which gives a cosine near 1.

**Linearized model.** A lazy model is well described by its first-order expansion around initialization,

$$
f_{\text{lin}}(x) = f(x; \theta_0) + \nabla_\theta f(x; \theta_0) \cdot (\theta_T - \theta_0).
$$

We compute the second term exactly with one forward-mode derivative, and then the loss of $$f_{\text{lin}}$$ on the
same 16 sequences. If training were lazy, this loss would be close to the trained model's loss.

**Reference points.** Two unrelated models can still score well above 0 on either similarity. We therefore also compare the trained
model with an initialization from another seed, and the two initializations with each other.

## Results

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_movement.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Two panels against model size, d4 to d9. Left: the distance the weights moved divided by their initial norm rises from 2.70 at d4 to 4.18 at d9, close to a dashed line that grows as the square root of width. Right: the distance moved per weight stays between 0.151 and 0.156, while the initial size per weight falls from 0.056 to 0.037."
    caption="Left: distance between the final and initial weights, divided by the norm of the initial weights. The dashed line grows as √width from d4. Right: the two parts of that ratio, as the root mean square (RMS) per weight. Both cover the attention and MLP weight matrices. Each model trains on 614.4M tokens at peak learning rate 0.003 with weight decay 0. Depth grows with width. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_laziness.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Four panels against model size, d4 to d9. Weight movement in the spectral norm rises from 5.6 to 11.1, and in the L2 norm from 2.7 to 4.2. Activation similarity between the trained model and its initialization stays between 0.05 and 0.06, the same as against another seed's initialization, while two initializations rise from 0.44 to 0.73. Kernel similarity to the initialization goes from 0.60 to 0.78, close to the other seed's values, while two initializations rise from 0.85 to 0.93. The linearized model's loss rises from 722 to 1,673, far above the initial loss near 8.8 and the trained loss near 3."
    caption="Top left: change in the weights divided by the initial norm, in the spectral norm and the L2 norm. Top right: linear CKA of the residual stream, averaged over blocks. Bottom left: cosine between neural tangent kernels on 64 examples. Bottom right: loss on 16 validation sequences for the initial model, the trained model, and the model linearized around initialization, on a logarithmic axis. Same runs as Figure 1. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_training.webp"
    class="z-depth-1 w-75"
    zoomable=true
    num=3
    alt="Weight norm divided by initial norm against training step, one line per model from d4 to d9. Every line starts at 1, rises steeply at first and flattens after about step 6,000. Larger models end higher, from 2.91 for d4 to 4.35 for d9."
    caption="Norm of the attention and MLP weights during training, divided by its value at initialization, $\lVert W_t \rVert_F / \lVert W_0 \rVert_F$. It is logged every 100 steps and is not smoothed. This is the size of the weights, not their distance from initialization. Same runs as Figure 1. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_equilibrium.webp"
    class="z-depth-1"
    zoomable=true
    num=4
    alt="Four panels from d8 runs at a constant learning rate. Weight size levels off at a lower value for higher weight decay, from 0.186 at weight decay 0.0333 to 0.035 at 0.9. Final weight size follows the square root of learning rate over twice the weight decay, slightly below the line. Gradient size is larger for higher weight decay. For query and key matrices, gradient size falls in proportion to one over weight size."
    caption="d8 runs at a constant learning rate (LR). Left: root mean square (RMS) of the attention and MLP weights, and of their gradients before clipping, at LR 0.003 and four weight decays (WD). Top right: final weight RMS of six runs. The dashed line is the predicted equilibrium, where the shrinkage from weight decay balances the growth from Adam updates. It is not fitted, and assumes that each update has RMS equal to the LR and is perpendicular to the weights. Bottom right: the query and key matrices only. Their dashed line has the slope of 1 / weight RMS, with its height fitted. Final values average the last 10 logged points, taken every 100 steps. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_decay.webp"
    class="z-depth-1"
    zoomable=true
    num=5
    alt="Weight size and gradient size during training for five weight decays under linear learning rate decay. At weight decay 0.1 and 0.3 the weights grow, peak and then shrink. At 0.9 they shrink throughout most of training. At 0.0111 they grow until late in training. Gradients are larger for higher weight decay and rise as the weights shrink."
    caption="The same two quantities for d8 runs whose LR decays linearly from 0.003 to 0, at five weight decays. Values are logged every 100 steps and are not smoothed. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_groups_weight.webp"
    class="z-depth-1"
    zoomable=true
    num=6
    alt="Weight size during training for five layer types, at four weight decays, and a summary panel. Query and key, value and output projection, MLP and output layer weights end at a lower value for higher weight decay. Embedding weights keep growing, to about 0.27 at weight decays 0.0333, 0.1 and 0.3 and to about 0.3 at 0.9. In the summary panel the first four types lie slightly below the predicted line."
    caption="Weight RMS by layer type, for the runs in Figure 4. The first five panels are at LR 0.003. The embedding has no weight decay in this code, so the labels in its panel give the weight decay of the other layers. Bottom right: final weight RMS of all six runs for the four types that have weight decay, with the same predicted line as in Figure 4. One seed."
%}

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_groups_gradient.webp"
    class="z-depth-1"
    zoomable=true
    num=7
    alt="Gradient size during training for five layer types, at four weight decays, and a summary panel. In every type gradients end larger at higher weight decay. In the summary panel gradients are larger where weights are smaller, and at a given weight size they are largest in the output layer, then the value and output projections."
    caption="Gradient RMS before clipping by layer type, for the same runs. The vertical ranges differ between panels. Bottom right: final gradient RMS against final weight RMS for all six runs. One seed."
%}
