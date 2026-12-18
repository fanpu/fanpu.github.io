---
layout: page
title: "Where did the 128 MiB go?"
description: "Part 1 · A visual plan for investigating kernel fusion on the DGX Spark"
permalink: /spark-investigation/
published: false
nav: false
sitemap: false
_styles: |
  .post { max-width: 800px; margin: 1.5rem auto 4rem; }
  .post-header { padding-bottom: 1.2rem; border-bottom: 1px solid #cbd5df; margin-bottom: 1.5rem; }
  .post-title { font-weight: 650; letter-spacing: -.03em; }
  .post article { font: 18px/1.58 Georgia,serif; }
  .post article h2, .post article h3 { font-family: system-ui,sans-serif; font-weight: 650; letter-spacing: -.02em; }
  .post article h2 { margin: 2.2rem 0 .95rem; font-size: 1.5rem; }
  .post article h3 { margin: 1.6rem 0 .65rem; font-size: 1.12rem; }
  .post article p, .post article ul { max-width: 690px; margin-left: auto; margin-right:auto; }
  .post article h2,.post article h3 { max-width:690px; margin-left:auto; margin-right:auto; }
  .post article a { color:#135f92; text-decoration:underline; text-underline-offset:3px; }
  .post article code { color:#172f44; background:#edf3f8; padding:.08rem .24rem; overflow-wrap:anywhere; }
  .post article figure { margin:1.55rem auto; font:14px/1.45 system-ui,sans-serif; }
  .post article figure img { display:block; max-width:100%; height:auto; margin:0 auto; }
  .post article figcaption { margin:.65rem auto 0; max-width:690px; color:#485b70; text-align:left; }
  .spark-plate { padding:16px; border:1px solid #d3dae2; background:white; color:#192732; border-radius:6px; }
  .spark-plate a { display:block; cursor:zoom-in; }
  .spark-plate img { width:100%; }
  .spark-plate .source { margin-bottom:.6rem; font-weight:600; letter-spacing:.01em; font-size:13px; }
  .spark-plate .labels { position:relative; height:2rem; margin-top:.32rem; font-size:13px; font-weight:650; }
  .spark-plate .labels span { position:absolute; text-align:center; border-top:3px solid currentColor; padding-top:.25rem; }
  .spark-plate .labels span:before,.spark-plate .labels span:after { content:''; display:block; position:absolute; top:-.48rem; height:.42rem; width:2px; background:currentColor; }
  .spark-plate .labels span:before { left:0; }
  .spark-plate .labels span:after { right:0; }
  .spark-plate .file { margin-top:.9rem; border-top:1px solid #e7ebef; padding-top:.8rem; }
  .spark-plate .op { background:#f6f8fb; padding:10px 12px; margin-top:.7rem; }
  .spark-plate .op img { max-width:518px; margin:.45rem 0 0; }
  .spark-plate .op b { color:#124e80; }
  .post article .meta { margin:1.7rem auto; padding:.6rem 1rem; border-left:3px solid #65869c; color:#445569; font:14px/1.6 system-ui,sans-serif; }
  .post article li { margin:.55rem 0; }
  @media(max-width:560px){ .spark-plate { padding:10px; } .post article {font-size:17px;} .spark-plate .labels {font-size:11px;} .spark-plate .source { font-size:12px; } .post article h2 {font-size:1.3rem;} }
---

**The idea for the rewrite** is to give readers the same clues we had.
Start with the profile, follow one query through the compiler, and
let readers predict what will disappear from the next trace. Keep the
7.4% result in the opening, but save the explanation of why we needed
a new backward kernel until we find the second use of the query.

This is a storyboard for [Part 1](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/).
The screenshots below are actual captures. The text around them
describes what each one would teach.

## 1. Pick a suspicious interval

Open with the existing step profile. Ask which bar is surprising.
Matrix multiplication is expensive, as expected. The puzzle is that
preparing queries and keys took **64.4 ms** per step, about as much
GPU time as attention itself at **63.2 ms**. Both numbers include
backward. Let the reader see the three lines of PyTorch responsible.

Then narrow the question. What executes between the last projection
and attention in a single layer? In Nsight Systems, expand the GPU
timeline, find `flash_fwd_kernel` in the second layer and read left.

<figure>
  <div class="spark-plate">
    <div class="source">Nsight Systems · Layer 2 · Time (ms)</div>
    <a href="/assets/img/posts/spark/investigation/timeline.webp" title="Open full-size capture"><img src="/assets/img/posts/spark/investigation/timeline.webp" width="1037" height="94" alt="Nsight Systems between 32.5 and 38 milliseconds. Two repeated pairs of Triton launches precede the FlashAttention forward kernel."></a>
    <div class="labels" aria-hidden="true"><span style="left:9.7%;width:33.55%;color:#096c9c">Pair A</span><span style="left:43.6%;width:32.3%;color:#a8480d">Pair B</span><span style="left:76.2%;width:21.6%;color:#374957">Attention</span></div>
  </div>
  <figcaption>Tap the image to enlarge. Follow the four launches between 32.88 and 36.69 ms. All four ran on CUDA stream 7. The viewer stacks neighboring events on two levels. The <a href="/assets/img/posts/spark/investigation/timeline.csv">six original events</a> include the preceding matrix product and the following attention call.</figcaption>
</figure>

**What would reconcile four launches with three lines of Python?**
Ask the reader to make a prediction before decoding the long names.
One plausible guess is that the first two blocks finish the query
and the next two finish the key. The compiler output lets us test it.

## 2. Follow the arguments

Switch to the `tlparse` report. Under IR dumps, open the forward
`inductor_output_code` entry. Look for the second attention call,
then scan upward for its query input, `buf52`. This gives the reader
a way to find the relevant code without knowing `buf46` in advance.

<figure>
  <div class="spark-plate">
    <div class="source">tlparse · IR dumps · Graph [0/0]</div>
    <a href="/assets/img/posts/spark/investigation/index-tl.webp" title="Open full-size capture"><picture><source media="(max-width: 599px)" srcset="/assets/img/posts/spark/investigation/index-tl-narrow.webp"><img src="/assets/img/posts/spark/investigation/index-tl.webp" alt="The forward inductor_output_code entry in the tlparse report is highlighted between the post-gradient graph and Triton kernel information."></picture></a>
  </div>
  <figcaption>Choose the forward file. Its first line identifies <code>0_forward</code>. File hashes and numbered kernel suffixes vary between compilations.</figcaption>
</figure>

Read the calls below from the bottom up. Line 1931 writes `buf52`.
Two of its arguments, `buf46` and `buf49`, also appear in the earlier
call on line 1922. Which one contains a full row?

<figure>
  <div class="spark-plate">
    <div class="source">1918–1919 · Allocate the two buffers</div>
    <a href="/assets/img/posts/spark/investigation/allocate.webp" title="Open full-size capture"><picture><source media="(max-width: 599px)" srcset="/assets/img/posts/spark/investigation/allocate-narrow.webp"><img src="/assets/img/posts/spark/investigation/allocate.webp" alt="buf46 is FP32 with shape 64 by 8 by 1024 by 64. buf49 ends in 1 instead of 64."></picture></a>
    <div class="source file">1922 · Third argument of the rotation kernel</div>
    <a href="/assets/img/posts/spark/investigation/write-call.webp" title="Open full-size capture"><picture><source media="(max-width: 599px)" srcset="/assets/img/posts/spark/investigation/write-call-narrow.webp"><img src="/assets/img/posts/spark/investigation/write-call.webp" alt="In the first call, buf46 follows buf41 and primals_3."></picture></a>
    <div class="op">Match argument 3 to <b>out_ptr0</b> in the signature on line 1070.
      <a href="/assets/img/posts/spark/investigation/write.webp" title="Open full-size capture"><img src="/assets/img/posts/spark/investigation/write.webp" alt="Line 1123 stores the rotated value tmp27 through out_ptr0."></a>
    </div>
    <div class="source file">1931 · Second argument of the scaling kernel</div>
    <a href="/assets/img/posts/spark/investigation/read-call.webp" title="Open full-size capture"><picture><source media="(max-width: 599px)" srcset="/assets/img/posts/spark/investigation/read-call-narrow.webp"><img src="/assets/img/posts/spark/investigation/read-call.webp" alt="In the second call for the query, buf46 follows the learned weights."></picture></a>
    <div class="op">Match argument 2 to <b>in_ptr1</b> in the signature on line 1194.
      <a href="/assets/img/posts/spark/investigation/read.webp" title="Open full-size capture"><img src="/assets/img/posts/spark/investigation/read.webp" alt="Line 1205 loads the value through in_ptr1 into tmp1."></a>
    </div>
  </div>
  <figcaption>Selected lines from the generated forward file in tlparse. Gold follows the data, blue marks the pointer. A repeated buffer name alone gives no direction. The store and load establish it. The <a href="/assets/img/posts/spark/investigation/compiler.txt">numbered source excerpts</a> include both signatures, the intervening key call and the input to attention.</figcaption>
</figure>

Now resolve the prediction. Pair A rotates and reduces the query,
then the key. Pair B scales and casts the query, then the key.
The query path connects **the first and third launches**. The
earlier draft's phrase “the second kernel” obscures this distinction.
For the post, add a small Q, K, Q, K key under the timeline once
the reader has worked it out.

## 3. Price the handoff

Pause on the two shapes. The final dimension of `buf46` is 64.
For `buf49` it is one. That is the difference between saving the
whole rotated row and saving its normalization factor.

- **One query tensor** occupies 64 × 8 × 1,024 × 64 × 4 bytes, or 128 MiB.
- **One layer** writes and reads the query and key, giving 512 MiB.
- **Seven layers** give 3.5 GiB of forward reads and writes. Use the first layer as a counterexample. Its forward pass already combined the work.

At a measured array bandwidth of 228 GB/s, the forward exchange
alone would take about 16.5 ms. Label it as an estimate. We can
count the values crossing a kernel boundary, but the trace cannot
tell us how many reads hit the cache.

## 4. Test the obvious fix

Show the proposed fused forward pass with the existing diagram.
It can finish scaling a row while the values are still in registers.
Before presenting the kernel, ask **can we delete the allocation
on line 1918?** Search for every occurrence of `buf46`. One is
near the end of the file, long after attention has finished.

<figure>
  <div class="spark-plate">
    <div class="source">The same six return positions, starting at index 62</div>
    <div class="op">Generated forward · line 2692<br><code><mark>buf46</mark>, buf47, buf49, buf51, buf52, buf53</code></div>
    <div class="op">Forward graph · line 1644<br><code><mark>add_10</mark>, add_11, rsqrt_5, rsqrt_6, convert_element_type_43, convert_element_type_44</code></div>
    <div class="op">Backward graph · line 1940<br><code>torch.ops.aten.mul.Tensor(<mark>add_10</mark>, rsqrt_5)</code></div>
  </div>
  <figcaption>Transcribed from the <a href="/assets/img/posts/spark/investigation/compiler.txt">saved graphs</a>. The two forward returns each have 262 entries. Matching the same position connects the compiler's buffer name to the graph's name. The backward graph uses that value again on lines 1948 and 1958.</figcaption>
</figure>

This is the turning point. Fusion can remove the immediate reread.
Backward still needs the rotated values. Now give readers the choice
between preserving a 128 MiB tensor and repeating two multiplies and
an addition per coordinate from the original BF16 inputs. Introduce
the two Triton kernels here, when the reader can explain why each
one exists. Keep the full derivative in the appendix.

## 5. Make a prediction and check it

Ask what should change if the implementation worked. In the second
layer we should see one forward launch, no full rotated buffer passed
to backward, and unchanged attention math. Each prediction needs a
different check.

- **Launches.** Compare the [recorded PyTorch events](/assets/img/posts/spark/investigation/layer2.csv) for the first profiled step of jobs 96 and 145. The four original calls sum to 3.370 ms. One `_rotary_qk_norm_fwd_kernel` took 1.669 ms in the other recording. Use these examples to check the launch pattern. The two profiles also differ in their loss implementation.
- **Saved tensors.** Check the new forward return and the arguments to the backward kernel. The [saved tensor lists](/assets/img/posts/spark/investigation/compiler.txt) contain 14 FP32 tensors of shape `(64, 8, 1024, 64)` before fusion and zero afterward. The backward kernel uses the original queries and keys, the sine and cosine tables, the learned weights and the saved reciprocals.
- **Accuracy.** Keep the comparison against the double-precision reference. Explain why a correct launch count cannot establish correct gradients.
- **Speed.** Use the [matched benchmark records](/assets/img/posts/spark/investigation/benchmarks.txt) from job 145. With the same loss and 200 timed steps per configuration, mean step time fell from 493.79 to 457.32 ms. That is the evidence for **7.4%**. Keep the later precision fix and tuning in a separate follow-up.

## What earns a place in the post

Use two primary tools in the main explanation. Nsight Systems shows
when the work ran. The tlparse report connects an allocation to the
instructions that use it. Put the saved records beside the relevant
claims so readers can inspect them without leaving the blog. Keep
Perfetto as an optional way to explore the PyTorch traces. A second
timeline earns space only if it answers a new question.

For each screenshot, keep one landmark, one question and the labels
needed to answer it. Show the time axis and the neighboring attention
call in the timeline. Keep the complete argument lists and the dtype
in the compiler view. Use static annotations and a readable caption,
with the full-resolution crop available on click. Avoid revealing
the answer in a label before the reader has seen the evidence.

Apply the same approach to Part 2. Find the gate kernel after the
projections, trace its two inputs back to their allocations, and ask
what backward needs if we stop writing both. This time the cost of
reconstruction is a 512-term dot product. The reader already knows
how to discover the tradeoff.

## Capture notes

The Nsight Systems screenshot comes from the original ten-step
baseline report, job 109. We reopened it to capture this view.
The driver did not support Unified Memory tracing, and Nsight Compute
could not access performance counters. Neither source measured
physical memory traffic for these kernels.

The original baseline, job 96, saved the generated files. To get
the browser view we recompiled its source at `a58b180` with
`TORCH_TRACE` enabled in job 1168. We opened the resulting log in
`tlparse`. The generated forward files matched except for 15 comments
containing cache paths. The report skipped four runtime metrics
entries. The generated code was present. All timing claims come
from the earlier records.

We cropped the screenshots, wrapped long source lines and added
highlights. The labels, brackets and return-position comparison
are editorial annotations. The linked extracts omit host and
process metadata. All raw reports stay local.
