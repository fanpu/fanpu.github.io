"""Figures for Part 7, Verifying Numerical Correctness.

p7-op-check: RESULTS.md, "Correctness checks", job 94. p7-clip-cascade:
results/hill/step868_vs952_clip.json, job 986.

Loss gap data: spark-llm-kernels results/full_run.jsonl (job 197, the original trainer),
results/paired/repeat42.json (job 215, the original trainer run again) and
results/paired/hill42.json (job 1125, the custom kernels). All three are full
9,375-step runs from model seed 42 and data seed 42, with 100 validations each.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from mlstyle import mpl as ms

from style import AFTER, BEFORE, DASH, INK, PANEL, YELLOW, names, note, save

REPO = Path.home() / "ml/spark-llm-kernels/results"

full = [json.loads(line) for line in open(REPO / "full_run.jsonl")]
steps = np.array([r["step"] for r in full])
original = np.array([r["job197_val_loss"] for r in full])
repeat = json.load(open(REPO / "paired/repeat42.json"))["evals"]
custom = json.load(open(REPO / "paired/hill42.json"))["evals"]
assert [e["step"] for e in repeat] == [e["step"] for e in custom] == list(steps)

gap_repeat = np.array([e["val_loss"] for e in repeat]) - original
gap_custom = np.array([e["val_loss"] for e in custom]) - original

# The numbers quoted in the post. The README in results/paired gives the same values.
assert abs(gap_custom[-1] - -0.000623) < 1e-6 and abs(gap_repeat[-1] - -0.000669) < 1e-6
assert abs(np.abs(gap_custom).mean() - 0.001787) < 1e-6
assert abs(np.abs(gap_repeat).mean() - 0.001906) < 1e-6
print("custom gap larger in", int((np.abs(gap_custom) > np.abs(gap_repeat)).sum()), "of 100 evaluations")

ZOOM_FROM = 4700
CUSTOM, RERUN = "#009E73", "#7d838d"      # lines need stronger colours than fills
fig, (a, b) = plt.subplots(2, 1, figsize=(4.8, 6.4))
late = steps >= ZOOM_FROM
for ax, sel in ((a, slice(None)), (b, late)):
    ax.axhline(0, color=INK, lw=1.2, zorder=1)
    ax.plot(steps[sel], gap_repeat[sel], color=RERUN, lw=2.0, zorder=2)
    ax.plot(steps[sel], gap_custom[sel], color=CUSTOM, lw=2.0, zorder=3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3f}".replace("-", "−") if v else "0"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Loss gap to original run")

a.axvspan(ZOOM_FROM, 9375, color=PANEL, lw=0, zorder=0)
a.set_xlim(0, 9375)
a.set_ylim(-0.012, 0.024)
a.set_yticks([-0.01, 0, 0.01, 0.02])
a.set_xticks([0, 3000, 6000, 9000])
ms.titles(a, "Whole run", small=True)
b.set_xlim(ZOOM_FROM, 9375)
b.set_ylim(-0.006, 0.006)
b.set_yticks([-0.006, -0.003, 0, 0.003, 0.006])
b.set_xticks([5000, 7000, 9000])
b.set_xlabel("Training step")
ms.titles(b, "Shaded part, y-axis zoomed 3×", small=True)

ms.fig_titles(fig, "The custom kernels stray from the\noriginal about as much as a rerun",
              key={"Custom kernels": CUSTOM, "Original run again": RERUN})
save(fig, "p7-loss-gap")
plt.close(fig)


def pow10(e):
    return f"$\\mathregular{{10^{{{e}}}}}$"


def sci(v):
    m, e = f"{v:.2e}".split("e")
    return f"{m} × {pow10(int(e))}"


def op_check():
    """Liger's RMSNorm weight gradient at the hidden norm against the two pass rules (job 94)."""
    n = 65536
    floor = np.sqrt(n) * 2.0**-23
    assert abs(floor - 3.05e-5) < 5e-8
    panels = [  # (heading, x label, training code, Liger, limit, limit label, x range, label side,
                #  shifts of the two value labels in points)
        ("2× rule on the absolute error", "Largest absolute error (log scale)",
         1.45e-4, 5.47e-4, 2 * 1.45e-4, "2× the training code's", (3e-5, 3e-2), "right", (-14, 20)),
        ("√n·ε rule on the relative error", "Error ÷ largest gradient value (log scale)",
         1.92e-7, 7.23e-7, floor, r"$\sqrt{n}\cdot\varepsilon$", (1e-7, 1e-4), "left", (12, 0)),
    ]
    print(f"op check: abs ratio {5.47e-4 / 1.45e-4:.2f}, rel margin {floor / 7.23e-7:.1f}x under sqrt(n) eps")
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.6))
    for ax, (head, xlab, ref, liger, lim, lim_lab, (lo, hi), side, dxs) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, 2.4)
        ax.axvspan(lim, hi, color=PANEL, lw=0, zorder=0)
        ax.axvline(lim, color=INK, lw=1.7, ls=DASH, zorder=1)
        right = side == "right"
        note(ax, f"Limit, {lim_lab}\n{sci(lim)}", (lim, 2.3), 6 if right else -6, 0, "left" if right else "right",
             "top", halo=False)
        note(ax, "Fails", (hi, -0.6), -7, 5, "right", "bottom", halo=False, fontweight=500)
        for yi, v, c, dx in ((1, ref, BEFORE, dxs[0]), (0, liger, AFTER, dxs[1])):
            ms.dots(ax, [v], [yi], c)
            note(ax, sci(v), (v, yi), dx, 8, "center", "bottom", halo=False)
        names(ax, [1, 0], ["Training\ncode", "Liger"])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pow10(int(round(np.log10(v))))))
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_xlabel(xlab)
        ms.titles(ax, head, small=True)
    ms.fig_titles(fig, "Liger fails the 2× rule\nand passes the √n·ε rule")
    save(fig, "p7-op-check")
    plt.close(fig)


def clip_cascade():
    """How one changed gradient reached 58 weight tensors through the clipping multiplier (job 986)."""
    d = json.load(open(REPO / "hill/step868_vs952_clip.json"))
    s = d["steps"][1]  # the first update with a nonzero learning rate
    assert d["job"] == "986" and s["lr"] > 0
    counts = [len(s["preclip_changed"]), len(s["native_changed"]["postclip_gradients"]),
              len(d["native_update_changed"]), len(d["forced_update_changed"])]
    assert counts == [1, 91, 58, 1], counts
    labels = ["Gradients\nbefore\nclipping", "Gradients\nafter\nclipping", "Weights\nafter\nAdamW",
              "Weights,\nsame\nmultiplier"]
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    x = np.array([0, 1, 2, 3.25])
    ax.bar(x, counts, width=0.62, color=[YELLOW] * 3 + ["white"], zorder=2)
    for xi, c in zip(x, counts):
        note(ax, f"{c}", (xi, c), 0, 4, "center", "bottom", 12)
    ax.axvline(2.625, color=INK, lw=1.7, ls=DASH)
    ax.annotate("Global norm\nmoves one\nfloat32 step", (0.66, 78), xytext=(0.02, 44), ha="center", va="center",
                fontsize=11, arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=INK, lw=2, shrinkA=2,
                                             shrinkB=2, connectionstyle="arc3,rad=-0.25"))
    ax.set_xticks(x, labels)
    ax.grid(False, axis="x")
    ax.set_xlim(-0.6, 3.85)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 30, 60, 91])
    ms.titles(ax, "One changed gradient\nreaches 58 weight tensors", ylabel="Parameter tensors that differ")
    save(fig, "p7-clip-cascade")
    plt.close(fig)


op_check()
clip_cascade()
print("ok")
