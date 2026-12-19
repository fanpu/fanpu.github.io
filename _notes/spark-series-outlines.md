# Training a small transformer faster on the DGX Spark: outlines

A short, beginner-friendly series about which kernel optimizations made
training faster and why. Each post covers one idea, has one main figure
(an exemplar GIF where motion helps) and uses one or two real numbers.
Add an interactive only when there's a strong reason for one.

Numbers come from `README.md`, `RESULTS.md` and `results/*.md` in the
`spark-llm-kernels` repo, with the job number where there is one. *(calc)*
marks arithmetic from measured inputs. **TK** marks a gap to check before
writing.

**Recurring setup.** A Llama-style model with 8 layers, hidden size 512, 8
heads of size 64, MLP width 1,792 and a vocabulary of 4,096. Each update
trains on 64 sequences of 1,024 tokens. The full run went from **83m 59s
to 47m 00s** end to end (jobs 197 and 1125).

**Ship order.** Posts 1 and 2 first. Post 1's roofline gets reused in 3, 4
and 5, and Post 6 is mostly one plot plus captions.

## 1. Where the time goes in a training step

**Goal:** the reader leaves with one mental model, that each kernel is
limited by either arithmetic or memory, and on this machine memory runs out
first.

- **Hook.** In the original trainer's profile (job 65), the matmuls took
  195.9 ms per step and the small elementwise kernels took 230 ms. The ops
  doing almost no math took the most time.
- **Two numbers for the machine.** It does 95.5 TFLOPS on a large bf16
  matmul and moves 228 GB/s through its shared CPU/GPU memory (job 66).
  Dividing them gives about 420 FLOPs per byte *(calc)*. A kernel below
  that ratio is waiting on memory.
- **A worked contrast.** `a + b` in bf16 does 1 FLOP per 6 bytes. The
  training-shape matmul 65536×512 @ 512×512 does about 255 FLOPs per byte,
  so its predicted ceiling is about 58 TFLOPS *(calc)*, and it measured
  52.9.
- **Free wins first.** Upgrading PyTorch from 2.9.1 to 2.14.1 took the big
  matmul from 63 to 95 TFLOPS and cut the projected run 12%. Compiling
  evaluation cut it another 7.8%.
- **Where the series goes.** Almost everything after this is a way to move
  fewer bytes.
- **Figures:** a roofline with the measured matmul shapes as dots and
  `a + b` far down the slope, a stacked bar of one step by kernel type, and
  the full-run before/after as the headline number.

## 2. Kernel fusion, or how to stop paying for memory twice

**Goal:** fusing two operations means the intermediate never leaves the
chip.

- **The three lines.** Rotary embedding, then RMS-normalize the queries,
  then the keys. One query tensor is 64×8×1024×64 bf16, which is 64 MiB
  *(calc)*.
- **Unfused vs fused.** Unfused, each line writes its result and the next
  line reads it back. Fused, it's one read and one write.
- **What `torch.compile` already does.** The compiler fuses many
  elementwise ops on its own. Hand-written kernels help where it stops, for
  example across the boundary with what the backward pass needs to keep.
- **Result.** 36.5 ms per step saved (job 145), −7.0% projected, and peak
  memory down from 14.41 to 13.44 GiB.
- **The twist.** Liger's RMSNorm ran 2× faster than the compiled version on
  its own (2.0 vs 4.0 ms, job 91), but it made the training step 25.7%
  slower (job 88). The lesson is to measure in the model. **TK:** why it was
  slower, presumably because it broke the compiler's own fusions.
- **Exemplar GIF:** data moving between memory and the chip, unfused vs
  fused side by side, with a running byte counter.
- **Other figure:** a before/after kernel trace.

## 3. Doing the cheap work before the matmul writes its output

**Goal:** a matmul computes its output tile by tile, and any elementwise op
can run on a tile before it's written out.

- **How a matmul kernel works, in one picture.** Each program loads row and
  column tiles, accumulates an output tile in registers, then writes it.
- **SwiGLU.** `silu(x W_gate) * (x W_up)`. Fused, the kernel computes the
  gate and up tiles together, applies the gate in registers and writes only
  the product.
- **Result.** This was the biggest single kernel win, 41.1 ms per step (job
  155) and −10.3% projected. Eval went from 2.62 to 2.05 s.
- **Same idea, smaller wins.** Merging the Q, K and V projections into one
  matmul gave −2.7%. Folding the residual add and the next RMSNorm into the
  down projection gave −0.9%.
- **Exemplar GIF:** an output tile filling up over the K loop, then the
  gate applied before it's written.
- **Other figure:** a bar chart of bytes written per MLP, unfused vs fused
  *(calc)*.

## 4. Recomputing is cheaper than remembering

**Goal:** saving activations for backward costs memory traffic, and
recomputing them costs FLOPs, which Post 1 showed are the cheaper side.

- **What backward needs.** Saved activations, and why.
- **The change.** Stop storing the gate and up pre-activations in forward,
  and recompute them in backward from the saved input. Those tensors are
  about 3.8 GB across 8 layers in bf16 *(calc)*, which matches the
  prediction recorded before the run.
- **Result.** The forward kernel went from 36.6 to 22.5 ms per step (8
  calls). The backward kernel went from 37.3 to 37.8 ms, so recomputing
  barely cost anything, and the projection fell 3.1% (job 171). **TK:** a
  one-line reason the backward stayed flat. The launch configuration was
  retuned, see `results/gated_v2.md` section P.
- **A nice detail.** Recompute in the same summation order and the values
  match bit for bit.
- **Figures:** activation memory over one forward and backward pass, stored
  vs recomputed, and paired bars for the forward and backward kernel times.

## 5. Softmax without the full matrix

**Goal:** the online softmax trick, which lets the loss and attention run
without ever materializing their big matrices.

- **Logits are big.** 65,536 tokens × 4,096 vocab is 512 MiB in bf16
  *(calc)*. Cross-entropy only needs each row's log-sum-exp and the target
  logit.
- **One-pass cross-entropy.** 14.4 ms per step saved (job 129).
- **Loss inside the output matmul.** Each 256-column tile writes its row max
  and sum of exponentials. Evaluation never writes the logits.
- **A cautionary note.** The first try at the backward half lost to cuBLAS
  (3.77 vs 3.36 ms on its own), and a bar set beforehand ruled it out.
  **TK:** what changed in the later version that saved 3.2 ms
  (`results/head_bwd.md`).
- **Attention, same trick.** Each layer's score matrix would be 1 GiB in
  bf16 *(calc)*. PyTorch's default FlashAttention backend already avoided
  building it, so be honest about where the saving came from. Fusing rotary
  and the norm into attention saved 31.4 ms per step (job 190), −8.7%.
- **Exemplar GIF:** online softmax on one toy row, with the running max and
  running sum updating as each tile arrives.
- **Other figure:** a tile walk over a causal attention matrix that skips
  the masked tiles.
- **Possible split:** this is the densest post. It could become 5a (loss)
  and 5b (attention).

## 6. The long tail of small wins

**Goal:** after the big ideas, speed comes from many changes under 1% each,
and measuring something that small is its own skill.

- **The waterfall.** Rows 16–42 of the README table take the projection
  from 55.1 to 46.2 minutes.
- **One paragraph each:**
  - grouping and persistent kernels for the MLP weight gradients (−1.1%,
    −0.1%)
  - TMA hardware copies (−0.4%)
  - overlapping the attention projection with the gate
  - alternating long and short attention tiles (−0.2%)
  - a pinned input buffer (0.68 ms per step, about 6 s per run)
  - **TK:** what "packed" gradients and residuals means
- **Measuring small wins.** The same code ranged from 0.500 to 0.508 s per
  step between jobs. That 1.6% swing is bigger than most of these wins,
  which is why every comparison ran as paired trials in both orders.
- **Figures:** the full 42-row waterfall coloured by post (this could also
  be the series cover), and paired A/B and B/A timings next to the
  run-to-run spread.

## 7. Checking that a fast kernel is still correct

**Goal:** fast is worthless if it's wrong, and "wrong" has to be measured
against noise.

- **Op check.** Compare against float64 and pass if the error is at most 2×
  PyTorch's own error. A kernel must never write into its inputs, and
  Liger's SiLU gate failed on exactly that.
- **Model check.** Two unmodified runs give the noise floor.
- **Full run.** Final loss was 2.930698, between the two original runs at
  2.930654 and 2.931339.
- **Determinism.** With fixed-order reductions, repeat runs matched bit for
  bit. With the usual reduction order, 57 of 58 differing tensors traced
  back to the gradient-clipping multiplier.
- **Figures:** the loss gap over training with the original-vs-original
  band shaded (`results/paired/index.html` already has this data).
- **Could shrink:** this could be a sidebar in Post 2 instead of its own
  post.
