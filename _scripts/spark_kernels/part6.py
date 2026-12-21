"""Figures for Part 6, Persistent Kernels, TMA and Overlap.

Data: spark-llm-kernels README.md, "Projected training time by configuration" (rows 1 to 42),
results/hill/README.md (the paired-trial tables of rows 18 to 42, named by job below) and
results/boundary_trial.md (row 17, jobs 256 and 258).

Figure 3 is drawn in architecture.html.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mlstyle import figsize
from mlstyle import mpl as ms
from mlstyle import tokens as T

from style import AFTER, ATTENTION, BEFORE, BLUE, INK, INK2, INK3, MEMORY, ORANGE, SKY, save

ms.use("blog")

# ---- Figure 1: waterfall of projected run time over README rows 1 to 42 ---------------------
# (row, step ms, eval s, projected min from the README, group)
# Groups: which post in the series covers each row. Rows 3b, 37 and 39 re-measure code that is
# already in place, so they are not changes.
rows = [
    ("1", 578.30, 6.877, 101.82, "start"),
    ("2", 500.13, 6.869, 89.59, "p1"), ("3", 500.13, 2.698, 82.64, "p1"),
    ("3b", 507.76, 2.628, 83.72, "re"), ("4", 507.76, 2.391, 83.32, "p1"),
    ("5", 492.85, 2.410, 81.02, "p5"), ("6", 456.58, 2.396, 75.33, "p2"), ("7", 451.40, 2.396, 74.52, "p2"),
    ("8", 408.29, 1.832, 66.85, "p3"), ("9", 401.68, 1.832, 65.82, "p3"), ("10", 388.69, 1.832, 63.79, "p4"),
    ("11", 377.69, 1.830, 62.07, "p3"), ("12", 374.14, 1.830, 61.51, "p3"), ("13", 370.84, 1.776, 60.90, "p5"),
    ("14", 367.57, 1.776, 60.39, "p5"), ("15", 335.89, 1.589, 55.13, "p5"), ("16", 328.15, 1.566, 53.88, "p3"),
    ("17", 316.24, 1.582, 52.05, "p6"), ("18", 310.90, 1.544, 51.15, "p6"), ("19", 308.07, 1.549, 50.72, "p6"),
    ("20", 307.40, 1.487, 50.51, "p6"), ("21", 304.44, 1.479, 50.03, "p3"), ("22", 303.11, 1.485, 49.84, "p6"),
    ("23", 302.64, 1.471, 49.74, "p6"), ("24", 302.16, 1.477, 49.67, "p6"), ("25", 302.27, 1.421, 49.60, "p6"),
    ("26", 299.72, 1.422, 49.20, "p6"), ("27", 296.20, 1.417, 48.64, "p6"), ("28", 292.35, 1.414, 48.04, "p6"),
    ("29", 291.70, 1.428, 47.96, "p6"), ("30", 290.11, 1.416, 47.69, "p6"), ("31", 289.80, 1.414, 47.64, "p6"),
    ("32", 289.21, 1.426, 47.57, "p6"), ("33", 288.27, 1.420, 47.41, "p6"), ("34", 287.79, 1.420, 47.33, "p6"),
    ("35", 286.30, 1.382, 47.04, "p6"), ("36", 285.84, 1.380, 46.96, "p6"), ("37", 285.50, 1.378, 46.91, "re"),
    ("38", 284.03, 1.384, 46.69, "p6"), ("39", 284.33, 1.382, 46.73, "re"), ("40", 283.60, 1.385, 46.62, "p6"),
    ("41", 281.89, 1.389, 46.36, "p6"), ("42", 281.08, 1.392, 46.24, "p6"),
]
for name, step, ev, proj, _ in rows:  # projection = 9,375 steps + 100 evals, as in Part 1
    assert abs((9375 * step / 1e3 + 100 * ev) / 60 - proj) < 0.015, name

GROUPS = {  # key, colour, label in the key
    "p1": (BEFORE, "Part 1, PyTorch and compiler"),
    "p2": (MEMORY, "Part 2, kernel fusion"),
    "p3": (BLUE, "Part 3, epilogue fusion"),
    "p4": (SKY, "Part 4, recomputation"),
    "p5": (ATTENTION, "Part 5, online softmax"),
    "p6": (ORANGE, "Part 6, this post"),
    "re": (T.MUTED[1], "Same code re-measured"),
}
names = [r[0] for r in rows]
proj = np.array([r[3] for r in rows])
groups = [r[4] for r in rows]
x = np.arange(len(rows))

# Totals quoted in the post (calculated from the README rows)
i15, i42 = names.index("15"), names.index("42")
tail = {g: sum(proj[i - 1] - proj[i] for i in range(i15 + 1, i42 + 1) if groups[i] == g) for g in ("p3", "p6", "re")}
small = sum(abs(proj[i] / proj[i - 1] - 1) < 0.01 for i in range(i15 + 1, i42 + 1))
print(f"rows 16-42: {proj[i15]:.2f} -> {proj[i42]:.2f} min ({1 - proj[i42] / proj[i15]:.1%} less); "
      f"saved by group {tail}; rows under 1%: {small} of {i42 - i15}")


def waterfall(ax, lo, hi):
    for i in range(lo, hi):
        if groups[i] == "start":
            ax.bar(x[i], proj[i], width=0.72, color=INK2)
            continue
        a, b = proj[i - 1], proj[i]
        c = GROUPS[groups[i]][0]
        ax.bar(x[i], abs(a - b), bottom=min(a, b), width=0.72, color=c, linewidth=0)
        if i + 1 < hi:  # connector to the next bar
            ax.plot([x[i] + 0.36, x[i] + 0.64], [b, b], color=INK3, lw=0.5, zorder=0)


fig, (top, bot) = plt.subplots(2, 1, figsize=figsize("blog", aspect=1.25))
waterfall(top, 0, len(rows))
top.set_ylim(0, 118)
top.set_xlim(-0.8, len(rows) - 0.2)
tick_rows = ["1", "5", "10", "15", "20", "25", "30", "35", "42"]
for ax in (top, bot):
    ax.set_xticks([names.index(r) for r in tick_rows], tick_rows)
top.annotate("101.8 min", (-0.36, proj[0]), xytext=(0, 3), textcoords="offset points", va="bottom",
             fontsize=8, color=INK2)
top.annotate("46.2 min", (x[-1], proj[-1]), xytext=(0, -4), textcoords="offset points", ha="right", va="top",
             fontsize=8, color=INK2)
# mark the zoomed range
top.axvspan(i15 + 0.5, len(rows) - 0.2, color=T.MUTED[1], alpha=0.22, lw=0, zorder=0)
top.annotate("Zoomed below", (i15 + 0.7, 104), fontsize=8, color=INK2, va="center")
top.set_ylabel("Projected run time (min)")
top.set_title("All 42 rows, from zero", fontsize=9, color=INK, pad=6)

waterfall(bot, i15 + 1, len(rows))
bot.annotate("55.13 min after row 15", (x[i15 + 1] + 0.36, proj[i15]), xytext=(4, 0), textcoords="offset points",
             ha="left", va="center", fontsize=8, color=INK2)
bot.annotate("46.24 min", (x[-1], proj[-1]), xytext=(0, -4), textcoords="offset points", ha="right", va="top",
             fontsize=8, color=INK2)
bot.set_xlim(i15 + 0.2, len(rows) - 0.2)
bot.set_ylim(44.6, 56)
bot.set_ylabel("Projected run time (min)")
bot.set_xlabel("Row of the README table")
bot.set_title("Rows 16 to 42, y-axis zoomed in", fontsize=9, color=INK, pad=6)

handles = [Patch(color=c) for c, _ in GROUPS.values()]
fig.legend(handles, [lab for _, lab in GROUPS.values()], loc="outside lower center", ncol=2, frameon=False,
           fontsize=8, handlelength=1.0, handleheight=0.8, columnspacing=1.4, labelcolor=INK)
ms.fig_titles(fig, "Projected run time after each change")
save(fig, "p6-waterfall")
plt.close(fig)

# ---- Figure 4: four paired trials of one change (jobs 1033 to 1036) -------------------------
pairs = [  # (label, control ms/update, trial ms/update), trial = projection overlap + pinned input
    ("Job 1033, seed 42", 283.27, 283.37),
    ("Job 1036, seed 7", 285.26, 284.01),
    ("Job 1035, seed 42", 285.04, 283.91),
    ("Job 1034, seed 7", 284.71, 283.11),
]
first = ["Control ran first"] * 2 + ["Trial ran first"] * 2
ctrl = np.array([p[1] for p in pairs])
trial = np.array([p[2] for p in pairs])
print(f"pairs: control {ctrl.mean():.2f} -> trial {trial.mean():.2f}, saving {ctrl.mean() - trial.mean():.2f} ms; "
      f"control-first {np.mean(ctrl[:2] - trial[:2]):.3f}, trial-first {np.mean(ctrl[2:] - trial[2:]):.3f}; "
      f"control range {ctrl.max() - ctrl.min():.2f} ms")

fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.62))
y = np.array([4.2, 3.2, 1.6, 0.6])
for yi, c, t in zip(y, ctrl, trial):
    ax.plot([c, t], [yi, yi], color=INK3, lw=1.0, zorder=1)
    d = c - t
    txt = f"{d:.2f} ms faster" if d > 0 else f"{-d:.2f} ms slower"
    ax.annotate(txt, (max(c, t), yi), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK2)
ms.dots(ax, ctrl, y, BEFORE)
ms.dots(ax, trial, y, AFTER)
ax.set_yticks(y, [p[0] for p in pairs])
ax.tick_params(axis="y", length=0)
for yy, lab in ((4.85, "Control ran first"), (2.25, "Trial ran first")):
    ax.annotate(lab, (282.45, yy), fontsize=8, color=INK, fontweight="bold", va="center")
ax.set_ylim(0.1, 5.25)
ax.set_xlim(282.4, 286.9)
ax.set_xlabel("Training time per update (ms)")
ms.titles(ax, "One change, four paired runs", key={"Control": BEFORE, "Trial": AFTER})
save(fig, "p6-paired")
plt.close(fig)


# ---- Paired trials behind the savings and order figures -------------------------------------
# (job, seed, first arm, control ms/update, trial ms/update). The jobs are the ones in the tables of
# results/hill/README.md and results/boundary_trial.md, and the times are the unrounded values in the
# result JSON files those tables link to, to three decimals. "control" first is the "_ab" pair, "trial" first the "_ba" pair.
TRIALS = {
    "17": [(256, 7, "control", 319.672, 318.328), (258, 7, "trial", 320.826, 319.512)],
    "18f": [(319, 42, "control", 313.461, 312.817), (320, 7, "trial", 315.339, 312.746)],
    "18b": [(328, 7, "control", 313.162, 310.996), (329, 42, "trial", 312.989, 309.853)],
    "22": [(398, 42, "control", 303.840, 302.961), (399, 7, "trial", 304.971, 303.255)],
    "24": [(450, 7, "control", 303.455, 302.056), (451, 42, "trial", 303.822, 302.399),
           (458, 42, "control", 302.284, 302.102), (459, 7, "trial", 303.290, 302.080)],
    "26": [(495, 7, "control", 300.759, 299.485), (496, 42, "trial", 301.689, 300.238),
           (509, 42, "control", 302.110, 300.239), (508, 7, "trial", 300.941, 298.933)],
    "27": [(534, 7, "control", 299.495, 296.656), (533, 42, "trial", 299.271, 295.581),
           (538, 42, "control", 298.486, 296.970), (539, 7, "trial", 300.224, 295.598)],
    "29": [(605, 42, "control", 292.617, 291.769), (606, 7, "trial", 292.896, 292.481),
           (615, 7, "control", 292.165, 291.289), (614, 42, "trial", 292.620, 291.241)],
    "30": [(622, 42, "control", 290.492, 289.635), (623, 7, "trial", 291.860, 290.551),
           (642, 7, "control", 290.967, 290.475), (641, 42, "trial", 291.709, 289.787)],
    "31v3": [(658, 7, "control", 291.843, 290.752), (657, 42, "trial", 291.559, 288.259),
             (676, 42, "control", 291.378, 290.346), (677, 7, "trial", 291.470, 289.834)],
    "31v4": [(680, 42, "control", 288.752, 289.481), (681, 7, "trial", 290.600, 289.596)],
    "35": [(793, 42, "control", 288.351, 287.205), (794, 7, "trial", 288.590, 287.331)],
    "pin": [(954, 42, "control", 284.587, 284.174), (953, 7, "trial", 284.104, 283.298),
            (981, 7, "control", 285.094, 284.629), (980, 42, "trial", 285.559, 284.480)],
    "40": [(1033, 42, "control", 283.272, 283.373), (1035, 42, "trial", 285.036, 283.912),
           (1036, 7, "control", 285.256, 284.008), (1034, 7, "trial", 284.706, 283.108)],
    "41": [(1112, 7, "control", 283.784, 282.026), (1091, 7, "trial", 284.728, 281.968),
           (1114, 42, "control", 283.835, 282.108), (1113, 42, "trial", 284.073, 281.475)],
    "42": [(1122, 42, "control", 281.589, 281.037), (1123, 7, "trial", 281.917, 281.118)],
}
# Mean savings (ms/update) the repo states for each comparison, checked against the pairs above.
STATED = {"17": 1.330, "18f": 314.40 - 312.78, "18b": 313.08 - 310.42, "22": 1.30, "24": 303.21 - 302.16,
          "26": 301.37 - 299.72, "27": 299.37 - 296.20, "29": 292.57 - 291.70, "30": 291.26 - 290.11,
          "31v3": 291.56 - 289.80, "31v4": 0.14, "35": 1.20, "pin": 0.69, "40": 284.57 - 283.60,
          "41": 284.10 - 281.89, "42": 0.68}
for k, v in TRIALS.items():
    got = np.mean([c - t for *_, c, t in v])
    assert abs(got - STATED[k]) < 0.015, (k, got, STATED[k])

SAME_CODE = 507.76 / 500.13 - 1  # rows 3 and 3b of the README, the same code on two days


# Short names on both figures, with the README row in brackets.
LABELS = {
    "17": "CPU work during AdamW (17)",
    "18f": "TMA in MLP forward (18)",
    "18b": "TMA in MLP backward (18)",
    "22": "TMA for attention outputs (22)",
    "24": "Packed skip gradients (24)",
    "26": "More packed skip gradients (26)",
    "27": "Grouped weight gradients (27)",
    "29": "Alternating tiles (29)",
    "30": "Fourth buffer (30)",
    "31v3": "Persistent vs three buffers (31)",
    "31v4": "Persistent vs four buffers (31)",
    "35": "Packed residuals (35)",
    "pin": "Pinned input reuse, jobs 953–981",
    "40": "Overlap and pinned input (40)",
    "41": "Tapered overlap (41)",
    "42": "Pinned input reuse (42)",
}


def savings_figure():
    """Ranked paired savings of the changes this post covers, as a share of the control's step time."""
    rows = []
    for k in ("17", "18f", "18b", "22", "24", "26", "27", "29", "30", "31v4", "35", "40", "41", "42"):
        ctrl = np.array([p[3] for p in TRIALS[k]])
        sav = np.array([p[3] - p[4] for p in TRIALS[k]])
        rows.append((LABELS[k], sav.mean(), sav.mean() / ctrl.mean() * 100, sav / ctrl * 100))
    rows.sort(key=lambda r: -r[2])
    for lab, m, pct, _ in rows:
        print(f"  {lab:34s} {m:5.2f} ms  {pct:.2f}%")

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=1.08))
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.62
    for yi, (_, m, pct, per) in zip(y, rows):
        ax.barh(yi, pct, height=h, color=ORANGE, zorder=2)
        ms.dots(ax, per, [yi] * len(per), INK, scale=0.8)
        ax.annotate(f"{m:.2f} ms", (1, yi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2, annotation_clip=False)
    ref = SAME_CODE * 100
    top = y[0] + 1.1
    ax.plot([ref, ref], [-0.6, top + 0.35], color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.annotate(f"Same code on two days,\nrows 3 and 3b ({ref:.1f}%)", (ref, top), xytext=(-5, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
    ax.annotate("Mean", (1, top), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK, fontweight="bold", annotation_clip=False)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, top + 0.6)
    ax.set_xlim(-0.32, 1.72)
    ax.set_xlabel("Step time saved (% of the control's step time)")
    ms.fig_titles(fig, "Every mean saving was under day-to-day noise",
                  "Bars are means over paired trials, dots are single pairs")
    for t in fig.texts:  # centre on the figure, since the long row names push the box right
        t.set_x(0.5)
    save(fig, "p6-savings")
    plt.close(fig)


def order_figure():
    """Mean saving with the control first against the trial first, for every four-pair change."""
    keys = ("24", "26", "27", "29", "30", "31v3", "pin", "40", "41")
    cf, tf = [], []
    for k in keys:
        cf.append(np.mean([c - t for _, _, f, c, t in TRIALS[k] if f == "control"]))
        tf.append(np.mean([c - t for _, _, f, c, t in TRIALS[k] if f == "trial"]))
        print(f"  {LABELS[k]:34s} control first {cf[-1]:.3f}  trial first {tf[-1]:.3f}")
    assert all(b > a for a, b in zip(cf, tf))

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.72))
    y = np.arange(len(keys))[::-1].astype(float)
    for yi, a, b in zip(y, cf, tf):
        ax.plot([a, b], [yi, yi], color=INK3, lw=1.0, zorder=1)
    ms.dots(ax, cf, y, INK3)
    ms.dots(ax, tf, y, INK)
    ax.set_yticks(y, [LABELS[k] for k in keys])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, y[0] + 0.6)
    ax.set_xlim(0, 4.4)
    ax.set_xlabel("Step time saved, mean of two pairs (ms)")
    ms.titles(ax, "Savings looked larger when the trial ran first",
              key={"Control ran first": INK3, "Trial ran first": INK})
    save(fig, "p6-order")
    plt.close(fig)


savings_figure()
order_figure()
print("ok")
