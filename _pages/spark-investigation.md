---
layout: page
title: "Why does layer 2 launch four kernels?"
description: "DGX Spark · Part 1 · Proposed walkthrough"
permalink: /spark-investigation/
published: false
nav: false
sitemap: false
_styles: |
  .post {max-width:780px;margin:1.5rem auto 4rem}
  .post-header {border-bottom:1px solid #cdd6df;padding-bottom:1.1rem;margin-bottom:1.5rem}
  .post-title {font-weight:650;letter-spacing:-.035em;line-height:1.15}
  .post article {font:18px/1.6 Georgia,serif}
  .post article p, .post article h2, .post article h3, .post article ul {max-width:680px;margin-left:auto;margin-right:auto}
  .post article h2 {margin-top:2.1rem;margin-bottom:1rem;font:650 1.54rem/1.24 system-ui,sans-serif;letter-spacing:-.022em}
  .post article h3 {margin-top:1.5rem;font:600 1.08rem/1.3 system-ui,sans-serif}
  .post article a {color:#125a8a;text-decoration:underline;text-underline-offset:3px}
  .post article code {color:#203c55;background:#f1f5f8;padding:.05em .19em;overflow-wrap:anywhere;font-size:.87em}
  .post article .language-python {max-width:680px;margin:1rem auto}
  .post article .language-python .highlight {background:#f3f7fa;border-radius:6px}
  .post article .language-python pre {padding:.85rem;line-height:1.7}
  .post article .language-python code {padding:0;background:transparent;font-size:clamp(11px,3.2vw,15px)}
  .post article .language-python .n {color:#173e5e}
  .post article .language-python .nf {color:#006859;font-weight:600}
  .post article .language-python .p, .post article .language-python .o {color:#5b5476}
  .post article .memo {border-top:1px solid #cdd6df;padding-top:.3rem;margin:2rem auto 0;font:15px/1.57 system-ui,sans-serif;color:#41556a}
  .post article .memo h2 {font-size:1.2rem;margin-top:1rem}
  .post article .memo li {margin:.5rem 0}
  @media(max-width:600px) {
    .post article {font-size:17px}
    .post article h2 {font-size:1.32rem}
    .post article .language-python pre {padding:.55rem}
  }
---

{% include spark-investigation/style.liquid %}

Our transformer runs the same three lines of PyTorch in each of its
eight layers. They rotate the queries and keys to encode token position,
then normalize each vector before attention.

```python
q, k = apply_rotary_pos_emb(q, k, cos, sin)
q = self.q_norm(q)
k = self.k_norm(k)
```

We added up the GPU time spent on these three lines and their
gradients across all eight layers. Over three profiled steps, they
averaged **64.4 ms per step**, slightly more than attention itself
at 63.2 ms. Why would rotating and rescaling vectors take as long
as computing attention?

A clue came from comparing two layers of the same model.

## What changes between layers?

Find the start of attention in each of the two Nsight Systems
captures below. Follow the blue blocks immediately to its left.
Each block represents one launch of a GPU function, or *kernel*.
How many launches does it take to prepare the queries and keys?

{% include spark-investigation/timeline.liquid %}

Layer 1 prepares both queries and keys in one launch. Layer 2 uses four.
We checked [all ten recorded steps](/assets/img/posts/spark/investigation/profile.csv).
The pattern held every time, with four launches in each of layers 2
through 8. Both layers process the same number of tokens, heads and
coordinates.

Layer 1 shows that a single launch is possible for these shapes. **What do the extra kernels in
layer 2 pass to one another?**

## Work backward from attention

The timeline gives us the order. To find the data dependencies,
we need the code PyTorch generated. In `tlparse`, open the forward
`inductor_output_code` file and search for the second call to
`_scaled_dot_product_flash_attention`.

Start at the **bottom** of the table. Attention takes the query
first and the key second. Find the launch that produces `buf52`,
then trace its inputs back one more step.

{% include spark-investigation/calls.liquid %}

**The query travels through launches 1 and 3.** The key travels
through 2 and 4. To verify which launch writes `buf46`,
match the arguments to the kernel definitions. In launch 1,
`buf46` is the third argument, `out_ptr0`. Line 1123 stores into it.
In launch 3, the same buffer is the second argument, `in_ptr1`.
Line 1205 loads from it.

Two buffers make that trip. Which one is worth eliminating?

{% include spark-investigation/shapes.liquid %}

Both tensors have 64 sequences × 8 heads × 1,024 tokens, or
524,288 rows. Each FP32 value occupies four bytes. The blue tensor
holds every coordinate of the rotated query. The orange tensor holds
the one number we need to scale each row, the reciprocal of its
root mean square.

Launch 1 has already used all 64 coordinates to calculate that number.
If we keep the row in registers long enough to multiply by the
reciprocal and the learned weights, we can finish the normalization
right there. This is *kernel fusion*.

## Can we delete the write?

Fusion eliminates launch 3's read of the rotated query. Before
deleting the write in launch 1, search the rest of the file for
`buf46`. It turns up again on **line 2692**, in the list of values
returned from the forward pass.

The backward pass uses different names. To find the rotated query
there, line up the values returned by the generated code with the
same positions in PyTorch’s graph of the forward pass.

{% include spark-investigation/returns.liquid %}

Now search for `add_10` in the backward graph. Three operations
use it. On line 1940, `aten.mul.Tensor(add_10, rsqrt_5)` multiplies
the rotated query by its reciprocal root mean square. The backward
pass needs the very row we planned to discard.

This leaves a choice. Save 64 rotated coordinates per row until
backward, or save the original 16-bit inputs and repeat the rotation.
We chose the latter. Each coordinate costs two multiplications and
one addition to reconstruct. We kept the reciprocal because saving
one number avoids repeating the entire reduction.

The same opportunity arises in reverse. Once the backward kernel
computes the gradient of the rotated row, it can apply the inverse
rotation immediately. That saves another round trip for a gradient
the same size as the row.

## What should disappear?

If our explanation is right, the next trace should show fewer
launches, and the saved tensors should tell us exactly which
allocations disappeared. We can check both before timing the trainer.

<figure class="spark-evidence">
  <table class="results" aria-label="Predictions checked against the original and first fused versions">
    <thead><tr><th>Check</th><th>Original</th><th>Fused</th></tr></thead>
    <tbody>
      <tr><td>Layer 2 preparation kernels</td><td>4</td><td>1</td></tr>
      <tr><td>Saved FP32 rotations</td><td>14</td><td>0</td></tr>
      <tr><td>Peak allocated memory</td><td>14.41 GiB</td><td>13.44 GiB</td></tr>
      <tr><td>Mean training step</td><td>493.79 ms</td><td><b>457.32 ms</b></td></tr>
    </tbody>
  </table>
  <figcaption>Use the <a href="/assets/img/posts/spark/investigation/layer2.csv">PyTorch traces</a> and <a href="/assets/img/posts/spark/investigation/compiler.txt">saved tensor lists</a> to check the mechanism. The profiles use different loss implementations. The <a href="/assets/img/posts/spark/investigation/benchmarks.txt">timings and memory measurements</a> come from a separate comparison with the same loss implementation, 20 warmup steps and 200 timed steps per run.</figcaption>
</figure>

Seven layers each saved a rotated query and a rotated key,
for 14 full FP32 tensors across the model. The first layer already handled
them differently. Counting a write and a read of each gives
**3.5 GiB of forward traffic per step**. This is a calculation from
the program. Caching affects how many bytes reach physical memory,
and the memory allocator can reuse storage between operations.

The measured result was **7.4% less time per training step** for
the combined forward and backward changes. Comparing the two layers
pointed us toward the optimization. Comparing the same trainer with
and without the change established the speedup.

<div class="memo" markdown="1">

## How this fits Part 1

This storyboard accompanies [the article](/blog/2026/spark-1-finding-opportunities-for-kernel-fusion/).
Keep the result in the introduction. Use the layer comparison to
introduce the investigation. Once readers find both uses of the
rotated row, show the Triton implementation and the numerical checks
from the draft. Keep the later precision fix separate.

Keep a screenshot only when readers can use it to answer a question.
Here they can count launches and compare allocation sizes. A menu
path fits in a sentence. When the relevant arguments span several
screens, line up the calls in a table and keep the original lines
available for inspection.

For the next posts, look for a comparison that would change a
reader's prediction. In Part 2, hold the input fixed and compare
two backward kernels. Which one finishes first, the one that reads
the saved projections or the one that computes them again? The
answer depends on the tile shape, so show the timings together.

### Where the evidence comes from

We reopened the original Nsight Systems report from job 109. The
ten steps establish the pattern. The two crops illustrate the first
one. The driver did not support Unified Memory tracing, and Nsight
Compute could not access the performance counters.

Job 96 saved the baseline compiler output. We recompiled the same
source with `TORCH_TRACE` in job 1168 to view it in `tlparse`.
The generated forward files matched apart from 15 comments with
cache paths. Four runtime metrics entries went unparsed. We used
the generated code from that report and the original timing records.
Kernel name suffixes can vary between runs, so we matched the order
of operations around attention.

</div>
