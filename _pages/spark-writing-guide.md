---
layout: page
title: Writing about GPU kernels
description: "A style guide for the DGX Spark series"
permalink: /spark-writing-guide/
published: false
nav: false
sitemap: false
_styles: |
  .post { max-width: 690px; margin: 1.3rem auto 4rem; }
  .post-header { border-bottom: 1px solid var(--global-divider-color); margin: 0 0 1.6rem; }
  .post-title, .post article h2, .post article h3 { font-weight: 600; letter-spacing: -.02em; }
  .post article { font: 17px/1.65 "Iowan Old Style", Georgia, serif; }
  .post article h2 { font-size: 1.55rem; margin: 2.3rem 0 .85rem; }
  .post article h3 { font-size: 1.22rem; margin: 1.5rem 0 .5rem; }
  .post article a { color: #185c8a; text-decoration: underline; text-underline-offset: 3px; }
  .post article code { background: #f3f6f9; color: #20354a; }
  .post article blockquote { border-left: 3px solid #0072b2; margin: 1.3rem 0; padding: .2rem 1.1rem; }
  .post article blockquote p:last-child { margin-bottom: 0; }
  .post article table { width: 100%; margin: 1.4rem 0; }
  .post article td, .post article th { vertical-align: top; padding: .65rem .4rem; text-align: left; border-bottom: 1px solid #d8dee4; font: 14px/1.48 system-ui,sans-serif; }
  .post article th { font-weight: 650; }
  .post article td:first-child { width: 26%; }
  .post article figcaption { font: 14px/1.45 system-ui,sans-serif; color: #53647b; }
---

**Write for someone who can read PyTorch and has never written a GPU kernel.**
By the end of a section, they should be able to predict what changes in a
specific experiment and explain why the result might differ from their
prediction.

## What the reference article does well

[Horace He and collaborators](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
begin with a reproducible observation about language models. Even greedy
decoding can produce different completions. The familiar explanation
involves concurrent execution and floating-point arithmetic. Their next
move is to test how much that explanation accounts for. A matrix product
can run repeatedly on a GPU and return identical bits.

The important editorial choice is to **change one condition while keeping
the example recognizable**. The authors compare a row computed by itself
with the same row computed inside a larger matrix. This separates
repeatability at a fixed shape from invariance to batch size. The reader
now has a reason to care about the distinction. The sections on
normalization, matrix multiplication and attention each introduce a new
way the distinction matters. Experiments return to the behavior of the
inference service.

The article uses conversational questions. The effective ones identify
a gap in the argument. If the answer to a question is simply the title
of the next section, omit the question. If two plausible explanations
predict different results, state those predictions and show the test.

## Building a section

**Start with a discrepancy the reader can quantify.** Give enough of
the setup to interpret it. For Part 1, comparing 64.4 ms with 63.2 ms
raises a more specific question than the total training time does.

> In our compiled training run, rotating and normalizing the queries and
> keys took 64.4 ms per step. Attention itself took 63.2 ms. The first
> computation operates independently on vectors of length 64. The second
> compares each query with up to 1,024 keys. Why did they take nearly
> the same time?

**Identify the missing variable.** In this example, counting arithmetic
ignores how often kernels exchange intermediate tensors through memory.
Show the generated calls and follow one named buffer from its producer
to every consumer. Define a reduction when the row sum first appears.

**Make a prediction the experiment can contradict.** Counting the two
large transfers in forward and backward gives roughly 33 ms at the
measured array bandwidth. Explain the cache assumption. Identify this
as a retrospective calculation. The original forecast was 38–44 ms.

**Give the reader the decisive comparison.** State the control, change,
metric and measurement window together. A reader who skips the derivation
should still be able to interpret the result.

> With the loss implementation fixed, fusing rotation and normalization
> reduced mean step time from 493.79 to 457.32 ms. We timed 200 steps
> after 20 warmup steps in each configuration. The 36.47 ms difference
> includes changes to both forward and backward.

**Close the question at the right level.** This experiment measures
training time. Confirming how many bytes reached device memory would
require hardware counters. The next section can ask why the same
optimization had little effect during validation.

## From conversational shorthand to technical prose

The original profiling paragraph used the phrase “That gets awkward
here.” It compressed two independent problems into a judgement. Name
both, then account for them in the method.

> CUDA launches are asynchronous. A Python call can return while its
> kernel is still executing, so a host timer around the call can omit
> part of the GPU work. Compilation also changes what a call represents.
> Several operations in the source can execute in a single kernel.
>
> We used a GPU trace to attribute execution time to kernels. To measure
> the effect on training, we timed a sequence of complete steps with
> CUDA synchronization at the boundaries.

The first paragraph explains why a measurement could mislead. The
second gives a method for each question. Removing the casual sentence
alone would have left the methodological gap intact.

### Sentence-level choices

* Use **we** for decisions and experiments. Give the hardware or
  compiler the verb when explaining behavior. “The compiler retained
  the rotated query for backward” identifies who made the decision.
* Prefer a technical noun to a vague pronoun when two objects could
  be the subject. “The forward kernel stopped writing the gate tile”
  tells the reader which operation changed.
* Give a symbol a single meaning. Introduce `dh` as the gradient
  of the loss with respect to `h`. After a derivation, identify which
  operation in the kernel evaluates the expression.
* Use a small numerical case to resolve a genuine ambiguity. With a
  gate input of zero, an up projection of six and an incoming gradient
  of one, the output is zero but the gate gradient is three. This
  explains why saving the output alone is insufficient.
* Attribute a timing to the narrowest comparison the experiment
  supports. The 0.44 ms in Part 2 is a net change across eight backward
  kernel calls. The extra products, avoided reads and new scheduling
  parameters all contribute to that measurement.
* Keep qualifications beside the claim they qualify. Move optional
  implementation history into a note only if removing it leaves the
  explanation and its limits intact.

## How the article uses figures

The [reference article](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
has **16 numbered figures** and a separate SVG cover. The cover
introduces variation in token choices before the prose explains it.
The following inventory distinguishes what the page implements from the
design choices we can reuse.

| Figures | What the visual contributes |
|---|---|
| 1 | Two editable operands show how limited precision removes digits from a sum. Highlight the information lost at the exact step where it disappears. |
| 2 | Six colored blocks contribute to one result in a different order on each replay. The changing order is the explanation. |
| 3–4 | Two diagrams change the observer's view of the same system. Holding the layout fixed makes the change in perspective visible. |
| 5–7 | Three RMSNorm diagrams vary batch size and the assignment of work. Axis labels and reduction arrows let readers compare the layouts directly. |
| 8–10 | Matrix diagrams reuse the visual vocabulary for a second dimension, partial products and padding. |
| 11 | A throughput plot compares two implementations across batch sizes. Hovering exposes the paired values. Its caption explains where the curves diverge. |
| 12–15 | Four attention diagrams isolate what changes with caching and partitioning. The final pair compares two ways of dividing the same sequence. |
| 16 | Two plots share a training-step axis, so a reader can align events in the reward and divergence curves. |

The body contains 12 static SVG diagrams. The four remaining figures
are the editable arithmetic example, a moving diagram and two
JavaScript-rendered charts. A small table handles a three-way runtime
comparison. Seven preformatted blocks and 11 optional margin notes
let readers inspect details without forcing every aside into the main
argument.

At a desktop viewport of 1,370 pixels, the body measured 660 pixels wide.
The page pairs 17-pixel serif prose with a 27.2-pixel line height,
13-pixel sans-serif captions and a separate monospace face for code.
A contents column sits beside the text. On a phone, figures stack with
their captions. For the Spark series, keep the blog's code highlighting
and the existing plot typography. Borrow the clear hierarchy and the
consistent alignment of related diagrams.

## When a control earns its place

**Default to a static figure.** Before adding a control, write down
one prediction the reader can test with it. Then sketch the clearest
static alternative. Keep the control only if it reveals a relationship
that is difficult to see in the static version and that the reader
needs for the next step of the argument.

In Part 1, halving the batch size halves the estimated traffic. A
sentence conveys the whole relationship. In Part 2, the point of the
tile experiment is that two lines slope in opposite directions.
A selector that shows only one timing at a time hides that result.

The RMSNorm example in Part 1 has a different purpose. With the first
input fixed at 3, where is the first output most sensitive to changes
in the second input? Moving the tangent shows that the slope starts at
zero, steepens and then flattens again. The reader can connect a local
derivative to the full curve before seeing the backward equation.
One slider is enough. The initial view should explain the example
even if the reader never touches it.

### When to animate

**Use motion when order, overlap or lifetime is the quantity being
explained.** The apparent GIF in Figure 2 is a
[JavaScript-driven SVG animation](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/js/atomic-add-viz-v2.js).
The script shuffles the order, draws each contribution, retains the
accumulated result briefly, then repeats. The page requests no GIF or
video files. An exported GIF would repeat the same recorded sequence
unless multiple orderings had been encoded in advance.

Consider the profiling diagram from Part 1. The two dashed lines
already show that Python returns before the kernel finishes. Playing
the sequence below adds a moving clock, but the reader can reach the
same conclusion at a glance. We use the static version in the post.
This version stays here as an example of where to stop.

{% include spark-timing.liquid interactive=true %}

### Choosing a visual for a new section

| Reader's question | Design |
|---|---|
| Which values survive? | Place two data-flow diagrams side by side or directly above one another. Keep shared inputs and outputs in the same positions. Label the intermediate with its shape, dtype and size. |
| What happens first? | Use an aligned timeline. Label the events and keep a static view of the complete sequence. If motion is essential, let readers start, pause, reset and step through it with a keyboard. Respect reduced-motion preferences. |
| Which quantity controls the result? | Show the relationship on labeled axes. If exploring it helps, let the reader vary one input. Start with the value used in the text. Show the calculation or measurement that changes and label the units. |
| Did a change help? | Use a table for a few exact comparisons. Plot a curve when the behavior between endpoints matters. Clearly identify measured, derived and illustrative values. |

A caption should state what stays fixed, what changes and what to infer.
For example, “Both tiles produce 8,192 outputs. Increasing the number
of pipeline stages while halving the terms per iteration slowed the
wider tile and accelerated the taller one. This comparison varies both
settings together.”

## Applying the guide across the series

| Part | Visual and question |
|---|---|
| 1 · Fusion | Trace one rotated row across the kernel boundary. Which consumer still needs it after forward? |
| 2 · MLP | Accumulate two products from the same input slice. At which iteration is applying the nonlinear gate valid? |
| 3 · Memory traffic | Draw a single floating-point value and its packed representation. Which exponent requires an exception lookup? |
| 4 · Output layer | Follow four logits through the loss and gradient. Which values can the matrix multiplication reconstruct? |
| 5 · Attention | Shade a causal attention matrix by tile. How often does backward reuse each key? |
| 6 · Scheduling | Align projection and gate work on a timeline. Which dependency determines when the last group finishes? |
| 7 · Correctness | Compare two baseline runs and an optimized run on a shared axis. How large is the optimized gap relative to ordinary variation? |

## Before publishing

Read the opening, the figures and the first sentence of each section
in isolation. They should convey the question, mechanism, result and
remaining uncertainty. Then check every number against the experiment
record, run the examples, inspect the phone layout and test the controls
with a keyboard. The explanation should remain useful with animation
paused and with every external link unopened.
