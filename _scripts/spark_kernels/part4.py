"""Figures for Part 4, Activation Recomputation.

Data: spark-llm-kernels results/gated_v2.md section P (job 171) and the isolated sweep notes in
results/gated_v2.jsonl (jobs 169 and 170). Shapes from the d8 model,
M = 65,536 tokens, K = 512 hidden, N = 1,792 MLP width, bf16.

Figures 3 and 4 are drawn in architecture.html.
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import figsize
from mlstyle import mpl as ms

from style import AFTER, BEFORE, INK, INK2, INK3, save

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

# ---- Figure 5: kernel time per step, measured, with the roofline floor (calculated) ---------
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


# ---- Figure 2: the four kernels on the roofline (calculated) --------------------------------
def roofline():
    ridge = PEAK / BW
    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.72))
    x = np.logspace(np.log10(40), np.log10(3000), 400)
    ax.plot(x, np.minimum(PEAK, BW * x) / 1e12, color=INK2, lw=1.6, zorder=1)
    ax.plot([ridge, ridge], [8, PEAK / 1e12], color=INK3, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.annotate(f"Ridge ≈ {ridge:.0f}", (ridge, 8.6), xytext=(4, 0), textcoords="offset points",
                ha="left", va="bottom", fontsize=8, color=INK2)
    ax.annotate("Compute roof\n95.5 TFLOPS", (2800, PEAK / 1e12), xytext=(0, 5), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color=INK2, linespacing=1.2)
    for group, rad, label_at in [("Backward", 0.25, (435, 47)), ("Forward", 0.3, (520, 68))]:
        pts = []
        for state, color in [("before", BEFORE), ("after", AFTER)]:
            flops, nbytes, _ = kernels[(group, state)]
            i = flops / nbytes
            t = min(PEAK, BW * i) / 1e12
            pts.append((i, t))
            ms.dots(ax, [i], [t], color, scale=1.2)
            above = state == "after"
            off, ha, va = {("Backward", True): ((-3, 6), "right", "bottom"),
                           ("Forward", True): ((5, -6), "left", "top")}.get((group, above), ((-7, 3), "right", "bottom"))
            ax.annotate(f"{i:.0f}", (i, t), xytext=off, textcoords="offset points",
                        ha=ha, va=va, fontsize=8, color=INK2)
        ax.annotate("", pts[1], xytext=pts[0], arrowprops=dict(
            arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=6, shrinkB=6, connectionstyle=f"arc3,rad={rad}"))
        ax.annotate(group, label_at, ha="left", va="top", fontsize=8, color=INK)
    ms.log_axis(ax, "x", [50, 100, 200, 500, 1000, 2000], fmt=lambda v, _: f"{v:g}")
    ms.log_axis(ax, "y", [10, 20, 50, 100], fmt=lambda v, _: f"{v:g}")
    ax.set_xlim(40, 3000)
    ax.set_ylim(8, 150)
    # Rotate the memory-roof label to the line's on-screen slope.
    fig.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(50, BW * 50 / 1e12), (100, BW * 100 / 1e12)])
    ax.annotate("Memory roof, 228 GB/s", (52, BW * 52 / 1e12), xytext=(5, -6), textcoords="offset points",
                rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)), rotation_mode="anchor", va="top",
                fontsize=8, color=INK2)
    ax.set_xlabel("Arithmetic intensity (FLOPs per byte, log scale)")
    ms.titles(ax, "Recomputing moves both MLP kernels past the ridge",
              ylabel="Roofline throughput (TFLOPS, log scale)",
              key={"Store pre-activations": BEFORE, "Recompute in backward": AFTER})
    save(fig, "p4-roofline")
    plt.close(fig)


# ---- Figure 6: launch configurations of the recomputing backward, isolated (jobs 169, 170) --
# results/gated_v2.jsonl notes p-dev-recompute-bitwise-and-isolated-times (job 169) and
# p-isolated-config-sweep (job 170). Key (BM, BN, BK, warps, stages), value ms per call.
OLD, CHOSEN = (64, 128, 64, 4, 3), (128, 64, 32, 4, 4)
SWEEP = {
    169: [(OLD, 5.756), (OLD, 5.6084), ((64, 128, 64, 8, 3), 5.5510), ((128, 64, 64, 4, 3), 5.3862),
          ((128, 64, 64, 8, 3), 6.1295), ((128, 128, 64, 8, 3), 7.0517), ((128, 128, 32, 8, 4), 7.5749),
          ((64, 128, 32, 4, 4), 6.1697), (CHOSEN, 4.8128), ((64, 64, 64, 4, 3), 5.0179),
          ((128, 256, 32, 8, 3), 20.8248), ((256, 128, 32, 8, 3), 14.7849)],
    170: [(OLD, 5.8237), (CHOSEN, 4.8260), ((128, 64, 32, 4, 3), 5.0202), ((128, 64, 32, 4, 5), 6.0010),
          ((128, 64, 32, 8, 4), 5.7442), ((128, 64, 64, 4, 4), 6.0430), ((128, 64, 16, 4, 4), 5.0073),
          ((64, 64, 32, 4, 4), 5.0331), ((64, 64, 32, 2, 4), 5.4383), ((128, 32, 32, 4, 4), 5.9134),
          ((64, 32, 32, 2, 4), 6.6521), ((256, 64, 32, 8, 4), 5.6194), (CHOSEN, 4.7191)],
}
STORED = {169: 5.0569, 170: 5.0031}  # backward reading the stored pre-activations, old configuration


def launch_configs():
    times = {}
    for job, rows in SWEEP.items():
        for cfg, t in rows:
            times.setdefault(cfg, []).append((job, t))
    assert len(times) == 21
    slower = [c for c, ts in times.items() if all(t > STORED[j] for j, t in ts)]
    print(f"configurations slower than reading the stored values in their own job: {len(slower)} of 21")
    order = sorted(times, key=lambda c: np.mean([t for _, t in times[c]]))
    XMAX = 8.0

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=1.0))
    ax.axvspan(min(STORED.values()), max(STORED.values()), color=BEFORE, alpha=0.35, lw=0, zorder=0)
    for row, cfg in enumerate(order):
        y = len(order) - 1 - row
        for _, t in times[cfg]:
            if t <= XMAX:
                ms.dots(ax, [t], [y], AFTER, scale=1.2 if cfg in (OLD, CHOSEN) else 0.9)
            else:
                ax.plot([XMAX], [y], ">", color=AFTER, ms=5, clip_on=False, zorder=5)
                ax.annotate(f"{t:.1f}", (XMAX, y), xytext=(-7, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8, color=INK2)
        if cfg in (OLD, CHOSEN):
            tmax = max(t for _, t in times[cfg])
            ax.annotate("Old configuration" if cfg == OLD else "Forward kernel's configuration, chosen",
                        (tmax, y), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=8, color=INK)
    ax.annotate("Reading the stored\npre-activations,\nold configuration", (max(STORED.values()), 2.5),
                xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK2,
                linespacing=1.2)
    labels = [f"{c[0]}×{c[1]}×{c[2]}, {c[3]}, {c[4]}" for c in order][::-1]
    ax.set_yticks(range(len(order)), labels)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_xlim(4.4, XMAX)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlabel("Backward kernel time per call, isolated (ms)")
    ms.titles(ax, "Most configurations made recomputing slower",
              ylabel="BM × BN × BK, warps, stages")
    save(fig, "p4-launch-configs")
    plt.close(fig)


roofline()
launch_configs()
