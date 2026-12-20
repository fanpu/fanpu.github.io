# Optimizing LLM Training on DGX Spark

The [proposed series map](../_pages/spark-series.md) gives each post one question, one central example and a result readers can check. Aim for 5–10 minutes including figures and code. The [shortened Part 1](../_archive/spark-series/2026-12-18-spark-1-finding-opportunities-for-kernel-fusion.markdown) is the only revised post so far. Review the map before splitting or renumbering the other drafts.

## Where to find the material

The last complete long draft of Part 1 is in blog commit `9cbf98413`. Its implementation, precision investigation and appendix remain available there. The existing MLP post and five outlines still use their original numbers. These numbers below follow the proposed map.

| Parts | Existing material | Experiments to revisit |
|---|---|---|
| 1–3 | Original Part 1 | Jobs 96, 109, 145 and replay 1168 for the trace. Job 143 for the one-row kernel checks. Job 160 isolates the epsilon cast in the compiled forward profile, separately from the combined trainer changes. |
| 4–7 | Original Part 2 | Jobs 155 and 166 for gate fusion and the redundant gradient conversion. Jobs 169–171 for recomputation and tile shape. Job 174 measures all the MLP changes together. |
| 8 | Original Part 5 | Jobs 173, 176, 179, 180 and 182–186 for the attention path. Separate the cost of storing Q and K from the combined training result. |
| 9–10 | Original Part 4 | Job 129 for one-pass cross-entropy. Jobs 183, 187 and 188 for reconstructing score gradients inside both products. |
| 11 | Original Part 3 | Use the fixed-order residual packing comparison and the exception counts in `results/hill/residual28.md`. |
| 12 | Original Part 6 | Compare the three batch orders in isolation before reporting the effect of the combined change. |
| 13–14 | Original Part 7 | Use the clipping replay for causality. Use the shared full-run evaluator on seed 42 to compare two original checkpoints with the optimized checkpoint. |

## Earlier seven-post plan

The following references retain the earlier numbering for the source drafts.

| Part | Question | Evidence to keep |
|---|---|---|
| [1. Finding Opportunities for Kernel Fusion](../_archive/spark-series/2026-12-18-spark-1-finding-opportunities-for-kernel-fusion.markdown) | Which temporary array can we remove? | Job 96 shows the query and key handoffs. Job 145 measures fusion in the full step. |
| [2. Optimizing the MLP](../_archive/spark-series/2026-12-18-spark-2-optimizing-the-mlp.markdown) | Which values should backward reconstruct? | Jobs 155, 166 and 171 isolate the changes. Job 174 tests them together. |
| [3. Eliminating Unnecessary Memory Traffic](../_archive/spark-series/2026-12-18-spark-3-eliminating-unnecessary-memory-traffic.markdown) | How can the next kernel recover the original bits? | Compare packed and dense residuals under fixed reductions. |
| [4. Optimizing the Output Layer](../_archive/spark-series/2026-12-18-spark-4-optimizing-the-output-layer.markdown) | Do we need a full array of score gradients? | Compute cross-entropy in one pass and fold the gradient into the two multiplies. |
| [5. Optimizing Attention](../_archive/spark-series/2026-12-18-spark-5-optimizing-attention.markdown) | When does repeating work get too expensive? | Count repeated uses of keys, then compare attention forward and backward. |
| [6. Closing the Remaining Gap](../_archive/spark-series/2026-12-18-spark-6-closing-the-remaining-gap.markdown) | Which small gains survive integration? | Start with specialization and grouped gradients. Use the three batch splits to explain overlap. |
| [7. Verifying Correctness](../_archive/spark-series/2026-12-18-spark-7-verifying-correctness.markdown) | How close are two runs of the original? | Replay clipping, then score the full runs with one evaluator. |

## Supporting material

- Part 1 · [GPU performance](https://horace.io/brrr_intro.html) · [reading a PyTorch trace](https://huggingface.co/blog/torch-profiler)
- Part 3 · [changing the layout of matrix weights](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#packed-down-weights-and-split-norm-backward)
- Part 4 · [506.47 and 492.11 ms per step](https://github.com/fanpu/spark-llm-kernels/blob/main/results/adopt_onepass_ce.md#timing-in-the-model-job-129) · [one kernel computes both gradients](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#compute-the-two-output-head-gradients-together)
- Part 6 · [four pairs of training runs](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#repeat-alternating-attention-in-the-other-order) · [Reusing one input buffer](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#select-the-full-run-input-path)
- Part 7 · [deliberately broken versions of RMSNorm](https://github.com/fanpu/spark-llm-kernels/blob/main/RESULTS.md#correctness-checks-jobs-94-95-111-and-112) · [200-step trials across four seeds](https://github.com/fanpu/spark-llm-kernels/blob/main/results/hill/README.md#compare-the-joint-head-with-the-original-across-four-seeds) · [100 validation gaps](https://github.com/fanpu/spark-llm-kernels/tree/main/results/paired)
