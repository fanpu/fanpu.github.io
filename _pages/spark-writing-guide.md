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

This page is for anyone drafting posts in the DGX Spark series. It covers
who the posts are written for, how they should sound, how to build an
argument out of measurements, and when a figure or an interactive control
is worth adding.

## Who the posts are for

The reader can read PyTorch and has trained a transformer, but has never
written a GPU kernel. They don't know why a tensor might take a round trip
through memory between two lines of Python, or what a profiler trace looks
like. After reading a post, they should be able to predict roughly what a
similar change would do to a different model, and they should know which
parts of that prediction the post actually tested.

## How the posts should sound

The posts should sound like the rest of this blog. That means first person,
with opinions, and with the occasional admission that something surprised
me. Use "I" for things I did or decided ("I profiled three training
steps"). Use "we" when walking the reader through a derivation ("if we
expand the gradient..."). When the hardware or the compiler is the one
acting, give it the verb ("the compiler kept the rotated query around for
the backward pass").

Here is how the [Gaussian processes post](/blog/2025/gaussian-processes/) opens.

> Deep learning is currently dominated by parametric models, which are
> models with a fixed number of parameters regardless of the size of the
> training dataset. [...] However, it's good to occasionally take a step
> back and remember that that is not all there is. [...] In this post we'll
> talk about Gaussian processes, a conceptually important, but in my
> opinion under-appreciated non-parametric approach with deep connections
> with modern-day neural networks.

The sentences vary in length, words like "however" and "but" connect them,
and the writer has a view. Posts in this series should read the same way.
A run of short declarative sentences with nothing joining them reads like a
translated spec, even when every sentence in it is correct.

Some habits make prose read as machine-written, so avoid them.

* Headings phrased as questions, like "Why does this matter?" A heading
  should name what the section covers.
* One-sentence paragraphs used for drama, and closing lines that restate
  the paragraph above them.
* "Not X, but Y" contrasts, lists of three for rhythm, and bolded "key
  insight" sentences.
* Em dashes, semicolons, and colons in the middle of ordinary sentences.

Casual phrasing is fine. The thing to watch for is a casual phrase that
hides a real problem. "Timing this gets awkward" hides two. CUDA launches
are asynchronous, so a timer on the CPU can stop before the kernel
finishes. The compiler can also fuse several lines of Python into one
kernel, so a timing for each line may not exist at all. Name both problems
and say how you measured around them, and keep the casual tone if you like.

## Building a post around one question

Each post answers one question about one part of the model. If answering a
second question needs its own experiment, it gets its own post.

An investigation usually moves through the steps below, although a short
section might need only two of them. Don't force every section into the
same shape.

1. **Start with something odd that you measured.** Give enough setup for
   the reader to see why it's odd. "Normalizing the queries took about as
   long as attention" raises a much sharper question than "training was
   slow".
2. **Find what explains it.** Usually it's a cost that the obvious
   accounting leaves out, such as an intermediate tensor that one kernel
   writes to memory and the next one reads back. Show the evidence
   directly, for example by following one named buffer from the kernel
   that writes it to every kernel that reads it.
3. **Predict before measuring.** Turn the explanation into a number the
   experiment could contradict, and show the arithmetic. A 64 MiB tensor
   written once and read once moves 128 MiB. At the 273 GB/s peak memory
   bandwidth on the GB10's spec sheet, that's at least
   $128 \times 2^{20} / (273 \times 10^{9}) \approx 0.49$ ms. Real kernels
   don't reach peak, so this is a lower bound, and the post should say so.
   If you only made the prediction after seeing the result, say that too.
4. **Show the comparison that decides it.** State the baseline, the
   change, the metric and how many steps you timed, all in one place. A
   reader who skipped the derivation should still be able to read the
   result.
5. **Stop at what the evidence shows.** A faster training step shows that
   the step got faster. It doesn't show which bytes stopped moving, since
   that would need hardware counters. Say which of the two the post
   measured.

When two explanations are both plausible and predict different results,
state both predictions and then show the test that separates them. That
is the best use of a question in the body of a post. A question that the
next heading simply answers can be cut.

## Technical precision

* Give every symbol one meaning, and define it where it first appears with
  its shape and dtype. If `dh` is the gradient of the loss with respect to
  `h`, it stays that for the whole series.
* Name the specific thing. "The forward kernel stopped writing the gate
  tile" is clearer than "it stopped writing it".
* Work a small example when an argument could go either way. A SwiGLU MLP
  computes $\mathrm{silu}(g)\,u$. With gate input $g = 0$, up projection
  $u = 6$ and incoming gradient 1, the output is 0, but the gradient with
  respect to $g$ is $\mathrm{silu}'(0) \cdot u = 0.5 \times 6 = 3$. So
  saving only the output isn't enough for the backward pass.
* Give every number its conditions, meaning the model, the batch size, how
  many steps were timed and how many were warmup. Say whether it was
  measured, calculated or estimated.
* Credit a speedup to the narrowest change the experiment isolates. If one
  change altered three things at once, the measured gain belongs to all
  three together.
* Keep a qualification next to the claim it qualifies. Implementation
  history that the argument doesn't need goes in a note or gets cut.

## What to borrow from the Thinking Machines article

Horace He's [Defeating Nondeterminism in LLM
Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
is the model for how these posts should argue. Two things in it are worth
copying.

The first is how it isolates a cause. The usual explanation for
nondeterministic inference is floating-point arithmetic combined with
concurrency. The article tests that explanation and finds that the same
matrix multiplication, run repeatedly on a GPU, returns identical bits. It
then changes one condition while keeping the example recognizable, by
computing a row on its own and then the same row inside a larger batch.
That separates repeatability from invariance to batch size, and the rest
of the article follows that one distinction through normalization, matrix
multiplication and attention.

The second is how it handles detail. Side points go into margin notes so
the main text keeps moving, and the diagrams reuse the same visual
vocabulary from section to section, so a reader who understood one diagram
can read the next one quickly.

Don't copy its look. The series keeps this blog's typography and code
highlighting.

## Figures, controls and animation

Start with a static figure. Most of what a post needs to show is a
comparison, and a static figure shows the whole comparison at once. Choose
its form by the question it answers.

| Question | Form |
|---|---|
| How does a layer work, and how big are its tensors? | An architecture diagram that reads from bottom to top, with the name and size of each tensor beside its line. |
| Which kernels run, how long do they take, and what goes through memory? | Kernels drawn as panels on a time axis, before on the left and after on the right. A panel's height is its time, and a line that crosses a panel's edge goes through memory. Part 2's Figure 1 is an example. |
| What runs first, and what overlaps? | An aligned timeline with every event labelled. |
| How does one quantity depend on another? | A plot with labelled axes and units. |
| Did a change help? | A table for a few exact numbers, or a plot when the trend between the endpoints matters. |

Add a control only if you can write down a prediction the reader will test
with it, and the static version can't show the same relationship. If the
point is that two lines slope in opposite directions, a selector that shows
one line at a time hides the point. One slider is usually enough, and the
figure should start at the value used in the text, so that it still makes
sense if nobody touches it.

Use animation only when order, overlap or lifetime is what's being
explained. Even then, include a static view of the whole sequence, let
readers pause and step through it with the keyboard, and respect the
reduced-motion setting.

A caption says what's held fixed, what changes, and what the reader should
take from it. If a figure mixes measured, calculated and illustrative
values, mark them differently and say in the caption which is which.

## Before publishing

* Read only the opening, the figures with their captions, and the first
  sentence of each paragraph. Together they should give the question, the
  mechanism, the result and what's still uncertain.
* Check every number against the experiment records in the
  `spark-llm-kernels` repo, and redo any arithmetic in the text.
* Read the post as if someone else wrote it. If it doesn't sound like this
  blog, fix that, then search for the habits listed under voice.
* Check the layout at phone width and try every control using only the
  keyboard.
* Make sure the post still makes sense with animation paused and with no
  links clicked.
