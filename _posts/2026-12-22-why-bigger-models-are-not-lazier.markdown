---
title: "Why Bigger Models Aren't Lazier"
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

A wide enough neural network can be trained while its weights barely move. The network then behaves like its linear
approximation around initialization, and its features stay close to the random ones it started with. This is called lazy training, and it is
the setting of neural tangent kernel (NTK) theory ([Jacot et al., 2018](https://arxiv.org/abs/1806.07572)). It suggests a simple guess, which is that
larger models are lazier.

We tested this on six language models, from d4 (4 layers, width 256) to d9 (9 layers, width 576), all trained with Adam at the same
peak learning rate. The guess is wrong. Relative to its initial weights, d9 moves 1.55 times as far as d4, and the linear approximation fails
at every size.

This does not contradict the theory. Width makes a network lazy only if the learning rate shrinks fast enough as the width
grows, and ours does not shrink at all.

## When Is a Network Lazy?

Laziness comes from how a model is scaled, and not from having many parameters
([Chizat et al., 2018](https://arxiv.org/abs/1812.07956)). For Adam we can see this with a rough argument about one hidden weight matrix of
size $$n \times n$$, where $$n$$ is the width.

**At initialization.** The entries have size about $$1/\sqrt{n}$$. A random matrix like this has a spectral norm of order 1, so its outputs
are about as large as its inputs.

**After an update.** Adam divides each gradient entry by a running estimate of its size, so every entry moves by about the learning rate $$\eta$$, at any width. If these
moves line up across the matrix, they change its spectral norm by about $$\eta n$$. Each entry of the next layer's activations then changes
by about $$\eta n$$ too.

**At the output.** The output weights also start with size about $$1/\sqrt{n}$$. Summing $$n$$ aligned changes of size $$\eta n$$, each multiplied by
$$1/\sqrt{n}$$, changes a logit by about

$$
n \cdot \frac{1}{\sqrt{n}} \cdot \eta n = \eta\, n^{3/2}.
$$

To keep this change the same size as the model grows, the learning rate has to fall as $$\eta \propto n^{-3/2}$$. The change in the hidden matrix
is then $$\eta n \propto 1/\sqrt{n}$$, which vanishes as the model gets wider. The output still learns, but the hidden weights hardly move. That is the lazy regime.
[Yang and Littwin (2023)](https://arxiv.org/abs/2308.01814) work this out carefully for Adam, and their scaling for hidden weights in the kernel regime is the same $$n^{-3/2}$$.

Our learning rate stays at 0.003. From d4 to d9 the width grows 2.25 times, so the lazy scaling would have cut it by
$$2.25^{3/2} \approx 3.4$$. Compared with that scaling, our learning rate gets larger as the model grows, so larger models should be
less lazy. The argument also says how the weights should move.

- **L2 norm.** Each entry moves about the same distance at any width, from a starting size of $$1/\sqrt{n}$$. Relative movement should
  grow as $$\sqrt{n}$$, or 1.5 times from d4 to d9.
- **Spectral norm.** It should grow between $$\sqrt{n}$$, if the updates are random noise, and $$n$$, if they line up fully. That is between 1.5 and
  2.25 times.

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

## Larger Models Move Further

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_movement.webp"
    class="z-depth-1"
    zoomable=true
    num=1
    alt="Two panels against model size, d4 to d9. Left: the distance the weights moved divided by their initial norm rises from 2.70 at d4 to 4.18 at d9, close to a dashed line that grows as the square root of width. Right: the distance moved per weight stays between 0.151 and 0.156, while the initial size per weight falls from 0.056 to 0.037."
    caption="Left: distance between the final and initial weights, divided by the norm of the initial weights. The dashed line grows as √width from d4. Right: the two parts of that ratio, as the root mean square (RMS) per weight. Both cover the attention and MLP weight matrices. Each model trains on 614.4M tokens at peak learning rate 0.003 with weight decay 0. Depth grows with width. One seed."
%}

Relative movement in the L2 norm grows from 2.70 at d4 to 4.18 at d9. That is 1.55 times, close to the predicted 1.5. The right panel shows where this comes
from. A typical weight moves about 0.15 at every size, while its initial size falls from 0.056 to 0.037. Larger models do not move their
weights further in absolute terms. They start from smaller ones.

The spectral norm grows faster, by 1.97 times (Figure 2, top left). This is inside the predicted range and above its lower end, which suggests that
the updates partly line up.

## Nothing Stays Near Initialization

{% include figure.liquid
    path="/assets/img/posts/weight_movement/p7_laziness.webp"
    class="z-depth-1"
    zoomable=true
    num=2
    alt="Four panels against model size, d4 to d9. Weight movement in the spectral norm rises from 5.6 to 11.1, and in the L2 norm from 2.7 to 4.2. Activation similarity between the trained model and its initialization stays between 0.05 and 0.06, the same as against another seed's initialization, while two initializations rise from 0.44 to 0.73. Kernel similarity to the initialization goes from 0.60 to 0.78, close to the other seed's values, while two initializations rise from 0.85 to 0.93. The linearized model's loss rises from 722 to 1,673, far above the initial loss near 8.8 and the trained loss near 3."
    caption="Top left: change in the weights divided by the initial norm, in the spectral norm and the L2 norm. Top right: linear CKA of the residual stream, averaged over blocks. Bottom left: cosine between neural tangent kernels on 64 examples. Bottom right: loss on 16 validation sequences for the initial model, the trained model, and the model linearized around initialization, on a logarithmic axis. Same runs as Figure 1. One seed."
%}

**The linear approximation fails.** Its loss is 722 at d4 and 1,673 at d9. The untrained models have a loss of about 8.8, so moving along the linear approximation to
the trained weights is far worse than not training at all.

**The activations are replaced.** Their similarity to initialization is 0.05 to 0.06 at every size. A trained model is no closer to its own
initialization than to one from another seed.

**The kernel changes too.** Here one part of NTK theory does show up. The theory says that the kernel at initialization becomes
deterministic as the width grows, and the kernels of two different initializations do become more alike, from 0.85 at d4 to 0.93 at d9. The theory also says that the
kernel stays fixed during lazy training, and that part fails. The similarity between the kernels before and after training is 0.60 at d4 and 0.78 at
d9. The rise could look like larger models getting lazier, but the trained kernel is about as close to another seed's initialization as to its
own. A more likely reading is that the kernels of larger models are more alike in general.

## Limits

- **Width and depth grow together** in these models, while the scaling argument is about width alone.
- **The argument gives growth rates and not thresholds.** It does not say how small the learning rate would have to be for d4 or d9 to become
  lazy, and we did not train a lazy model for comparison.
- **The widths cover a factor of 2.25.** That is enough to see a trend, but not to pin down an exponent.
- **Each size was trained with one seed.**
