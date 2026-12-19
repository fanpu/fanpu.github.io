"""Figures for Part 4, Activation Recomputation.

Data: spark-llm-kernels results/gated_v2.md section P (job 171). Shapes from the d8 model,
M = 65,536 tokens, K = 512 hidden, N = 1,792 MLP width, bf16.
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import figsize
from mlstyle import mpl as ms

from style import AFTER, BEFORE, INK, INK2, save

ms.use("blog")

M, K, N, LAYERS = 65536, 512, 1792, 8
MiB, GiB = 2**20, 2**30
X = M * K * 2            # bf16 MLP input, saved
H = M * N * 2            # bf16 gated product silu(g) * u, saved for the down weight gradient
PRE = 2 * M * N * 2      # bf16 gate and up pre-activations, saved only when stored

# ---- Figure 1: saved MLP activations over one step (calculated) -----------------------------
# Each forward layer saves its tensors, and each layer's backward frees them, last layer first.
def staircase(per_layer):
    held = [0] + [per_layer * i for i in range(1, LAYERS + 1)] + [per_layer * i for i in range(LAYERS - 1, -1, -1)]
    return np.array(held) / GiB


stored = staircase(X + H + PRE)
recomp = staircase(X + H)
assert abs(stored.max() - recomp.max() - 3.5) < 1e-9
t = np.arange(len(stored))

fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.6))
ax.step(t, stored, where="post", color=BEFORE, lw=2.2)
ax.step(t, recomp, where="post", color=AFTER, lw=2.2)
ax.fill_between(t, recomp, stored, step="post", color=BEFORE, alpha=0.14, lw=0)
ax.axvline(LAYERS, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.annotate("", (LAYERS + 0.5, recomp.max()), xytext=(LAYERS + 0.5, stored.max()),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
ax.annotate("3.5 GiB", (LAYERS + 0.75, 3.3),
            ha="left", va="center", fontsize=8, color=INK2, linespacing=1.2)
ax.set_xticks([LAYERS / 2, LAYERS + LAYERS / 2], ["Forward", "Backward"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(0, 2 * LAYERS)
ax.set_ylim(0, 6.9)
ax.set_yticks([0, 2, 4, 6])
ms.titles(ax, "Recomputing frees 3.5 GiB at the peak", ylabel="Saved MLP tensors (GiB)",
          key={"Store pre-activations": BEFORE, "Recompute in backward": AFTER})
save(fig, "p4-saved-memory")
plt.close(fig)

# ---- Figure 2: kernel time per step, measured, with the roofline floor (calculated) ---------
BW, PEAK = 228e9, 95.5e12
F = 2 * M * K * N                       # FLOPs of one 65,536 x 512 x 1,792 matmul
W1, WD = 2 * N * K * 2, K * N * 2
DOUT = M * K * 2
kernels = {  # name: (FLOPs per call, bytes per call, measured ms per step over 8 calls, job 171)
    ("Forward", "before"): (2 * F, X + W1 + PRE + H, 36.615),
    ("Forward", "after"): (2 * F, X + W1 + H, 22.542),
    ("Backward", "before"): (F, DOUT + WD + PRE + PRE, 37.314),
    ("Backward", "after"): (3 * F, DOUT + WD + X + W1 + PRE, 37.754),
}


def floor_ms(flops, nbytes):
    return LAYERS * max(nbytes / BW, flops / PEAK) * 1e3


fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.6))
width = 0.36
GAP = 1.25  # distance between the forward and backward groups
for gi, group in enumerate(["Forward", "Backward"]):
    for j, (state, color) in enumerate([("before", BEFORE), ("after", AFTER)]):
        flops, nbytes, measured = kernels[(group, state)]
        x = gi * GAP + (j - 0.5) * (width + 0.04)
        ax.bar(x, measured, width=width, color=color)
        ax.annotate(f"{measured:.1f}", (x, measured), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK2)
        fl = floor_ms(flops, nbytes)
        ax.plot([x - width / 2, x + width / 2], [fl, fl], color=INK, lw=1.4, ls=(0, (2, 1.4)))
ax.annotate("Roofline floor\n(calculated)", (GAP + 0.5 * (width + 0.04) + width / 2, floor_ms(*kernels[("Backward", "after")][:2])),
            xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK2, linespacing=1.2)
ax.set_xticks([0, GAP], ["Forward", "Backward"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, 2.95)
ax.set_ylim(0, 44)
ms.titles(ax, "Forward 14 ms faster, backward 0.4 ms slower",
          ylabel="Time per step, 8 calls (ms)",
          key={"Store pre-activations": BEFORE, "Recompute in backward": AFTER})
save(fig, "p4-kernel-times")
plt.close(fig)

for k, (fl, by, meas) in kernels.items():
    print(k, f"intensity {fl / by:.0f} FLOPs/byte, floor {floor_ms(fl, by):.1f} ms, measured {meas} ms")
