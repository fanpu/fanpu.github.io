"""Figures for Part 7, Verifying Numerical Correctness.

Data: spark-llm-kernels results/full_run.jsonl (job 197, the original trainer),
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

from style import AFTER, BEFORE, INK3, save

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
print("ok")
