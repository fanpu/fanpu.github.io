---
title: "Kernel Optimizations for Transformer Training on the DGX Spark, Part 7: Verifying Numerical Correctness"
published: false
short_title: "Verifying Numerical Correctness"
series: spark-kernels
part: 7
layout: distill
tags: [machine-learning]
cover: mueller_lake_steps.webp
cover_preview: mueller_lake_steps_preview.webp
caption: Mueller Lake, Canterbury, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "How I checked that hand-written kernels still train the same model, by measuring every difference against the noise that PyTorch itself produces."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

A faster kernel is only worth having if it trains the same model. In bf16,
"the same" can't mean identical bits, because two runs of the unmodified
trainer already disagree with each other. So every check in this project
measured a kernel's error against the error PyTorch makes on its own. At the
end, one full run with all the custom kernels reached a validation loss of
2.930698. Two runs of the original trainer reached 2.931339 and 2.930654, so
the custom-kernel run landed between them.

This last post covers the three levels of checking every kernel went
through, from one operation up to a full training run, and what it took to
make two runs repeat exactly.

{% include spark-kernels-series.liquid %}

## Why exact equality is the wrong test

A hand-written kernel often adds numbers up in a different order than
PyTorch's kernel did. Floating point addition isn't associative, so the last
bits of the result change. In bf16 those last bits are coarse. Values between
1 and 2 are spaced $$2^{-7}$$ apart, so one rounding step is between 0.39% and
0.78% of the value.

So the useful question is whether a kernel's difference is bigger than
reordering alone would cause. That needs a more accurate reference, and a
measure of how far PyTorch itself sits from it.

## The op check against float64

The op check, `kernels/checks.py` in the kernel repo, tests one operation in
isolation. It runs the training code's version and the replacement on copies
of the same inputs and weights, under bf16 autocast, at this model's real
shapes and a few small odd ones. It also computes the same math in float64,
which keeps 53 significant bits against bf16's 8, and treats that as the true
answer. For the output and for every input and parameter gradient, it
measures each version's largest absolute error against float64.

The rule is that the replacement's error may be at most twice the training
code's error. I like this rule because it sets its own tolerance. An RMSNorm
over 512 values and a softmax over 4,096 logits have very different natural
errors, and the 2× rule needs no separate tolerance for each.

I added one exception to the rule after the first round of checks, for
parameter gradients. The weight gradient of an RMSNorm is a sum over every
row of its input. For the RMSNorm on the 512-wide residual stream, which I'll
call the hidden norm, that is all 65,536 tokens of a step. Liger Kernel's RMSNorm, from an open-source
library of Triton kernels, failed there with 3.77 times the training code's
error. Both versions accumulate that sum in float32, just in
different orders. When you add $$n$$ float32 numbers, the error from the
summation order is expected to be around $$\sqrt{n}$$ times float32's machine
epsilon $$\epsilon = 2^{-23}$$. So a parameter gradient also passes if its
relative error against float64, meaning its largest absolute error divided by
the gradient's largest value, is at most $$\sqrt{n}\,\epsilon$$. At the
hidden norm,

$$
\begin{aligned}
\sqrt{65536} \times 2^{-23} &= 256 \times 1.19 \times 10^{-7} \\
&\approx 3.05 \times 10^{-5}.
\end{aligned}
$$

Liger's relative error was about 40 times under that limit, so it passes.
Figure 1 shows both rules on this gradient. Outputs and input gradients keep
the plain 2× rule.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p7-op-check.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=1
    alt="Two strips on log axes, each with a grey dot for the training code, a green dot for Liger and a vertical limit line with a shaded failing region to its right. Top strip, absolute error: training code 1.45 × 10^-4, limit 2.90 × 10^-4, Liger 5.47 × 10^-4 inside the failing region. Bottom strip, relative error: training code 1.92 × 10^-7, Liger 7.23 × 10^-7, limit 3.05 × 10^-5 far to the right."
    caption="The two rules applied to the weight gradient of Liger's RMSNorm at the hidden norm, where the sum runs over n = 65,536 rows. Light grey is the training code and green is Liger, and a value in the shaded region fails. Liger's absolute error is 3.77 times the training code's, over the 2× limit, while its relative error sits about 40 times under √n·ε. Both axes span three powers of ten. The errors are measured (job 94), and the limits are calculated from them."
%}

To check that the check works, the repo has deliberately broken RMSNorms.
One multiplies the correct output by 1.001, a 0.1% error that is smaller
than one bf16 rounding step. Another uses ten times the correct epsilon. The
RMSNorm runs on float32 inputs in training, so the check compares float32
outputs, and both kernels fail it by error ratios in the hundreds or
thousands (Table 1 below).

## A kernel never writes into its inputs

The op check also compares every input, parameter and incoming gradient
before and after the forward and backward pass, and fails a kernel that
changed any of them. The third broken RMSNorm in the repo returns the right
values but writes its output into its input's memory, and the op check fails
it for that alone. Reusing an input's memory saves an allocation, and it can
even be correct at one call site.

Liger's SiLU gate does exactly this. The gate computes
$$\mathrm{silu}(g) \cdot u$$ from the gate projection $$g$$ and the up
projection $$u$$, and its backward pass writes the two gradients into the
memory of $$g$$ and $$u$$. Inside Liger's own MLP module those two tensors are
temporaries that nothing reads again, so the module passes. My kernel
benchmark, though, reused the same input tensors across timing calls, and in
job 86 the gate's numbers came out as NaN. The op check now tests the gate on
its own and fails it for the write, and I made "never write into inputs" a
rule for every kernel in the project.

## The model check and its noise floor

The op check looks at one operation. The model check, `bench/model_check.py`,
trains the whole model for 200 steps from the same seed and data order three
times, twice without the kernel and once with it. The two unmodified runs
give the **noise floor**, which is how far the trainer drifts from itself.

The noise floor isn't zero, because the compiled backward pass isn't
deterministic. In job 95 the two unmodified runs had identical losses at step
0, before any update, but their gradients differed by up to 0.72% of a
parameter's largest gradient value. The weight gradients come out of bf16
matrix multiplies, and on that parameter, the layer-0 query projection, 0.72%
is the size of one bf16 rounding step. A different summation order had
flipped a rounding.

Table 1 puts the broken RMSNorms through both checks.

<p class="table-caption"><b>Table 1.</b> The op check fails all three broken RMSNorms, two on their error ratios and one on the write into its input. The error ratio is the largest over the output and gradients. In the 200-step model check, only the in-place write moves the validation loss more than a second run of the unmodified trainer does. Measured in jobs 94 (op check, hidden norm) and 95 (model check, compared with the first unmodified run).</p>
<table class="data-table">
  <thead>
    <tr><th>Kernel</th><th>Op check<br>error ratio</th><th>Step-0<br>loss change</th><th>Validation loss<br>change at step 200</th></tr>
  </thead>
  <tbody>
    <tr><td>Unmodified rerun</td><td>n/a</td><td>0</td><td>−1.34 × 10⁻²</td></tr>
    <tr><td>Output × 1.001</td><td>7.61 × 10³</td><td>8.78 × 10⁻⁴</td><td>−6.95 × 10⁻³</td></tr>
    <tr><td>Ten times epsilon</td><td>349</td><td>−1.68 × 10⁻²</td><td>4.47 × 10⁻³</td></tr>
    <tr><td>Writes into input</td><td>1 (write)</td><td>1.58 × 10⁻²</td><td>3.23</td></tr>
  </tbody>
</table>

Because the forward pass was deterministic, the step-0 loss is the sharpest
signal the model check has, and it does move for all three broken kernels.
After 200 steps, though, the scaled and epsilon versions are inside the noise
floor's 0.0134. A short training run only catches a kernel that breaks
training outright, which is why the op check's verdict is the one that
counts.

## The full run

A drift too small for 200 steps could still add up over the full 9,375. The
only way to check that is to train the whole schedule. Job 1125 trained with
all the custom kernels in 47m 00s and evaluated 100 times along the way. I
compared it with job 197, the original trainer, and with job 215, the
original trainer run a second time from the same seeds.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p7-loss-gap.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=2
    alt="Two panels of validation loss minus the original run's, against training step. The top panel covers all 9,375 steps. A green line for the custom kernels and a grey line for a second run of the original trainer both start near +0.02, then settle into wiggles within about 0.005 of zero. The bottom panel zooms into steps 4,700 to 9,375, where the two lines cross each other repeatedly and both end at about -0.0006."
    caption="Validation loss of the custom-kernel run (green, job 1125) and of a second run of the original trainer (grey, job 215), each minus the original run (job 197), at all 100 evaluations. All three runs used model seed 42 and data seed 42, and each loss is as its own trainer measured it. The green line wanders from zero about as much as the grey one does. All values are measured."
%}

The two lines behave alike. Averaged over the 100 evaluations, the absolute
gap to job 197 was 0.00179 for the custom kernels and 0.00191 for the
original rerun, and the custom-kernel gap was the larger of the two in 50
evaluations out of 100. Both gaps are largest at the start, 0.0213 at step
94 for the custom kernels and 0.0202 at step 188 for the rerun, and both end
near $$-0.0006$$.

The final losses quoted at the top come from scoring all three checkpoints
with the original evaluator on the same 1,023,000 validation tokens. On that
shared evaluator the custom-kernel model scored 0.000641 below job 197 and
0.000044 above job 215.

This is one run on one seed, so it shows that the custom kernels didn't
visibly change where training ends up, and no more than that. They do move
the very first update more than a rerun does. The learning rate starts
at zero during warmup, so this comparison uses the first update with a
nonzero learning rate. On seed 42 that update differed from the two original runs by 1.686% and 1.690%
in relative L2 norm, while the two original runs differed from each other by
0.780%.

## Making runs repeat exactly

A floor of zero would be better still, since then any difference would
point at a change. In the optimized trainer, a few
reductions, including the sums that build the embedding gradient, don't add
their terms in a fixed order. Once those sums and the reductions used for
logging were made fixed-order, fifteen optimized
configurations, which differed only in speed changes from earlier posts,
finished 200 updates with identical weight hashes. That held on each of two
seeds, across 30 runs per seed. All their training losses, the 604 RMS
statistics the trainer logs, and their top predictions matched too.

With the usual reduction order, a one-bit difference spreads further than
I expected. Replaying the first update of two optimized runs (job 986), only
the embedding gradient differed before gradient clipping. The trainer clips
gradients with PyTorch's `clip_grad_norm_` and a maximum norm of 1.0. It
computes one global norm $$\lVert \nabla \rVert$$ over all gradients, and
when that is above 1 it multiplies every gradient by
$$1/(\lVert \nabla \rVert + 10^{-6})$$. The two global norms were 17.570116
and 17.570114. Between 16 and 32, float32 values are
$$2^{4} \times 2^{-23} = 2^{-19} \approx 1.9 \times 10^{-6}$$ apart, so
these are neighbouring float32 values. That moved the clipping multiplier from
0.0569148138 to 0.0569148213, which changed every clipped gradient, and 58
weight tensors came out different after the AdamW step (Figure 3). Forcing both replays to use the same multiplier left only the embedding
different. A diff of the weights would have blamed 58 tensors for one changed
gradient.

{% include figure.liquid
    path="/assets/img/posts/spark-kernels/p7-clip-cascade.webp"
    class="img-fluid arch-figure"
    zoomable=true
    num=3
    alt="Bar chart of parameter tensors that differ between two replays of the same first update, out of 91. Gradients before clipping: 1. Gradients after clipping: 91. Weights after AdamW: 58. Past a dashed divider, weights after AdamW when both replays use the same clipping multiplier: 1."
    caption="How one changed gradient spread through the first update with a nonzero learning rate, in a replay of two optimized runs (job 986). Only the embedding gradient differed before clipping. Its effect on the global norm changed the clipping multiplier, so all 91 clipped gradients differed and 58 weight tensors came out different after AdamW. With both replays forced to use the same multiplier (right of the dashed line), only the embedding differed. All counts are measured."
%}

## Wrapping up

The habit I'd keep from this project is to compare every difference with a
measured floor, the training code's own error against float64 for one op and
a second run of the original trainer for training. Broken kernels are worth
building too, since they show what each check can see. Here the op check
flagged a 0.1% error by a factor of thousands, while the validation loss
after 200 steps couldn't tell it from noise. Over the series a full run went
from 83m 59s to 47m 00s, and on the one seed I ran in full it still lands
between two runs of the original trainer.
