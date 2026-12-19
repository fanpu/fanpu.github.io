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

from style import AFTER, BEFORE, INK, INK2, INK3, save

REPO = Path.home() / "ml/spark-llm-kernels/results"
ms.use("blog")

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
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
late = steps >= ZOOM_FROM
for ax, sel in ((a, slice(None)), (b, late)):
    ax.axhline(0, color="#c3c7cd", lw=0.9, zorder=0)
    ax.plot(steps[sel], gap_repeat[sel], color=BEFORE, lw=1.5, zorder=2)
    ax.plot(steps[sel], gap_custom[sel], color=AFTER, lw=1.5, zorder=3)
    ax.set_xlabel("Training step")

pct = FuncFormatter(lambda v, _: f"{v:+.3f}" if v else "0")
a.set_xlim(0, 9375)
a.set_ylim(-0.012, 0.024)
a.set_yticks([-0.01, 0, 0.01, 0.02])
a.yaxis.set_major_formatter(pct)
a.axvspan(ZOOM_FROM, 9375, color=INK3, alpha=0.10, lw=0, zorder=0)
a.set_xticks([0, 3000, 6000, 9000])
a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ms.titles(a, "Whole run", ylabel="Validation loss minus the original run's", small=True)

b.set_xlim(ZOOM_FROM, 9375)
b.set_ylim(-0.006, 0.006)
b.set_yticks([-0.006, -0.003, 0, 0.003, 0.006])
b.yaxis.set_major_formatter(pct)
b.set_xticks([5000, 7000, 9000])
b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ms.titles(b, "Shaded part, y-axis zoomed 3×", small=True,
          key={"Custom kernels": AFTER, "Original run again": BEFORE})

ms.fig_titles(fig, "The custom kernels stray from the original about as much as a rerun does")
save(fig, "p7-loss-gap")
plt.close(fig)

def pow10(e):
    return f"$\\mathregular{{10^{{{e}}}}}$"  # IBM Plex Sans has no superscript minus glyph


def sci(v):
    m, e = f"{v:.2e}".split("e")
    return f"{m} × {pow10(int(e))}"


def op_check():
    """Liger's RMSNorm weight gradient at the hidden norm against the two pass rules (job 94)."""
    n = 65536
    floor = np.sqrt(n) * 2.0**-23
    assert abs(floor - 3.05e-5) < 5e-8
    panels = [  # (heading, x label, training code, Liger, limit, limit label, x range, label side)
        ("2× rule on the absolute error", "Largest absolute error against float64 (log scale)",
         1.45e-4, 5.47e-4, 2 * 1.45e-4, "2× the training code's", (3e-5, 3e-2), "right"),
        ("√n·ε rule on the relative error, n = 65,536", "Absolute error ÷ the gradient's largest value (log scale)",
         1.92e-7, 7.23e-7, floor, "√n·ε", (1e-7, 1e-4), "left"),
    ]
    print(f"op check: abs ratio {5.47e-4 / 1.45e-4:.2f}, rel margin {floor / 7.23e-7:.1f}x under sqrt(n) eps")
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 3.9))
    for ax, (head, xlab, ref, liger, lim, lim_lab, (lo, hi), side) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.7, 1.75)
        ax.axvspan(lim, hi, color=INK3, alpha=0.10, lw=0, zorder=0)
        ax.axvline(lim, color=INK2, lw=0.9, zorder=1)
        ax.annotate(f"Limit, {lim_lab}\n{sci(lim)}", (lim, 1.75), xytext=(4 if side == "right" else -4, -3),
                    textcoords="offset points", ha="left" if side == "right" else "right", va="top", fontsize=8,
                    color=INK2, multialignment="left")
        ax.annotate("Fails", (hi, -0.7), xytext=(-5, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color=INK2)
        for yi, v, c in ((1, ref, BEFORE), (0, liger, AFTER)):
            ms.dots(ax, [v], [yi], c)
            ax.annotate(sci(v), (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=INK)
        ax.set_yticks([1, 0], ["Training code", "Liger"])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pow10(int(round(np.log10(v))))))
        ax.set_xlabel(xlab)
        ax.set_title(head, fontsize=9, color=INK, fontweight="bold", pad=6)
    ms.fig_titles(fig, "Liger fails the 2× rule and passes the √n·ε rule")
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
    labels = ["Gradients\nbefore clipping", "Gradients\nafter clipping", "Weights\nafter AdamW",
              "Weights after AdamW,\nsame multiplier"]
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    x = np.array([0, 1, 2, 3.25])
    ax.bar(x[:3], counts[:3], width=0.62, color=INK2)
    ax.bar(x[3], counts[3], width=0.62, color=INK3)
    for xi, c in zip(x, counts):
        ax.annotate(f"{c}", (xi, c), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.axvline(2.625, color=INK3, lw=0.8, ls=(0, (3, 2)))
    ax.annotate("Global norm moves\none float32 step", (0.69, 78), xytext=(0, 40), ha="center", va="center",
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8,
                                                        shrinkA=4, shrinkB=2, connectionstyle="arc3,rad=-0.25"))
    ax.set_xticks(x, labels, fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 3.8)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 30, 60, 91])
    ms.titles(ax, "One changed gradient reaches 58 weight tensors",
              ylabel="Parameter tensors that differ (of 91)")
    save(fig, "p7-clip-cascade")
    plt.close(fig)


op_check()
clip_cascade()
print("ok")
