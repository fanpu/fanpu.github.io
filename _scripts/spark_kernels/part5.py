"""Figures for Part 5, Online Softmax for Cross-Entropy and Attention.

The GIF uses a made-up row of 16 logits in 4 tiles. Nothing in it is measured.
"""
import io

import matplotlib.pyplot as plt
import numpy as np
from mlstyle import mpl as ms
from PIL import Image

from style import INK, INK2, INK3, ORANGE, OUT

ms.use("blog")
plt.rcParams["figure.constrained_layout.use"] = False

Z = np.array([0.4, 1.2, -0.3, 0.8, 2.5, 0.1, 1.7, -0.6, 1.1, 2.0, -1.0, 0.6, 0.9, 3.1, 1.5, 2.2])
TILE = 4
NT = len(Z) // TILE
FOLDED, UNSEEN = "#7d838d", "#c3c7cd"
CURRENT = ORANGE
GAP = 0.9
XS = np.array([i + (i // TILE) * GAP for i in range(len(Z))])
DPI = 150

# The recurrence, tile by tile, kept so the frames can show each intermediate value.
steps = []
m, l = -np.inf, 0.0
for t in range(NT):
    zt = Z[t * TILE:(t + 1) * TILE]
    m_new = max(m, zt.max())
    alpha = float(np.exp(m - m_new)) if np.isfinite(m) else 0.0
    add = float(np.exp(zt - m_new).sum())
    steps.append(dict(t=t, m_old=m, m_new=m_new, alpha=alpha, l_old=l, add=add, l_new=l * alpha + add))
    m, l = m_new, l * alpha + add
direct_m = Z.max()
direct_l = float(np.exp(Z - direct_m).sum())
assert abs(l - direct_l) < 1e-12 and m == direct_m
LSE = m + np.log(l)
assert abs(LSE - np.log(np.exp(Z).sum())) < 1e-12


def fmt(x):
    return f"{x:.2f}".replace("-", "−")


def frame(seen, current, m_line, m_dashed, old_w, new_w, status, l_text=None, check=False):
    """seen: tiles already folded into (m, l). current: tile being read, or None."""
    fig = plt.figure(figsize=(4.8, 3.75))
    fig.text(0.5, 0.955, "Online softmax reads the row one tile at a time", ha="center", va="center",
             fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.5, 0.875, status, ha="center", va="center", fontsize=8.6, color=INK2, linespacing=1.35)

    ax = fig.add_axes([0.11, 0.48, 0.74, 0.31])
    for i, (x, z) in enumerate(zip(XS, Z)):
        t = i // TILE
        if t == current:
            fc, ec, tc = CURRENT, CURRENT, INK
        elif t in seen:
            fc, ec, tc = FOLDED, FOLDED, INK2
        else:
            fc, ec, tc = "white", UNSEEN, INK3
        ax.bar(x, z, width=0.72, color=fc, edgecolor=ec, linewidth=0.9, zorder=2)
        ax.annotate(fmt(z), (x, z), xytext=(0, 2 if z >= 0 else -2), textcoords="offset points",
                    ha="center", va="bottom" if z >= 0 else "top", fontsize=6.4, color=tc, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.axhline(0, color=INK3, lw=0.6, zorder=1)
    reach = [t for t in seen] + ([current] if current is not None else [])
    if reach:
        x1 = XS[(max(reach) + 1) * TILE - 1] + 0.5
        if m_dashed is not None:
            ax.plot([XS[0] - 0.5, x1], [m_dashed, m_dashed], color=INK3, lw=1.1, ls=(0, (3, 2)), zorder=3)
        if m_line is not None:
            ax.plot([XS[0] - 0.5, x1], [m_line, m_line], color=INK, lw=1.3, zorder=3)
            ax.annotate(f"$m$ = {fmt(m_line)}", (1, m_line), xycoords=("axes fraction", "data"),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK,
                        annotation_clip=False)
    for t in range(NT):
        xc = XS[t * TILE:(t + 1) * TILE].mean()
        ax.annotate(f"Tile {t + 1}", (xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -4),
                    textcoords="offset points", ha="center", va="top", fontsize=8,
                    color=INK if t == current else INK2)
    ax.set_xlim(XS[0] - 0.8, XS[-1] + 0.8)
    ax.set_ylim(-1.75, 3.9)
    ax.set_xticks([])
    ax.set_yticks([-1, 0, 1, 2, 3])
    ax.set_ylabel("Logit $z$")

    bx = fig.add_axes([0.11, 0.135, 0.74, 0.24])
    y_run, y_chk = (0.62, 0.15) if check else (0.4, None)
    h = 0.22
    bx.barh(y_run, old_w, height=h, left=0, color=FOLDED, zorder=2)
    if new_w > 0:
        bx.barh(y_run, new_w, height=h, left=old_w, color=CURRENT, zorder=2)
    bx.annotate("Running sum $\\ell$", (0, y_run + h / 2), xytext=(3, 2), textcoords="offset points",
                va="bottom", fontsize=8, color=INK2)
    if l_text:
        bx.annotate(l_text, (old_w + new_w, y_run), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    if check:
        bx.barh(y_chk, direct_l, height=h, color="white", edgecolor=INK, linewidth=0.9, zorder=2)
        bx.annotate("Ordinary softmax, all 16 at once", (0, y_chk + h / 2), xytext=(3, 2),
                    textcoords="offset points", va="bottom", fontsize=8, color=INK2)
        bx.annotate(f"{direct_l:.4f}", (direct_l, y_chk), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    bx.set_xlim(0, 4.6)
    bx.set_ylim(0, 1)
    bx.set_yticks([])
    bx.set_xlabel("Sum of $e^{z - m}$ over the logits read so far")

    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


frames, durations = [], []


def add(img, ms_):
    frames.append(img)
    durations.append(ms_)


def ease(n):
    return [(k + 1) / n for k in range(n)]


add(frame([], None, None, None, 0, 0,
          "Start with running max $m = -\\infty$ and running sum $\\ell = 0$.\nNo logits have been read yet."),
    2200)

seen = []
for s in steps:
    t, mo, mn, a, lo, ad, ln = s["t"], s["m_old"], s["m_new"], s["alpha"], s["l_old"], s["add"], s["l_new"]
    lbl = f"$\\ell$ = {lo:.2f}" if t else None
    if t == 0:
        arrive = f"Tile 1 arrives. Its largest logit, {fmt(mn)}, becomes the running max $m$."
        add(frame(seen, t, mn, None, 0, 0, arrive + "\n "), 1300)
    elif mn > mo:
        arrive = (f"Tile {t + 1} raises the max from {fmt(mo)} to {fmt(mn)}, so every old term shrinks by\n"
                  f"$e^{{{fmt(mo)} - {fmt(mn)}}}$ = {a:.3f}. Multiply $\\ell$ by {a:.3f}.")
        add(frame(seen, t, mn, mo, lo, 0, arrive, lbl), 1500)
        for f in ease(7):
            w = lo * a ** f
            add(frame(seen, t, mn, mo, w, 0, arrive, f"$\\ell$ = {w:.2f}"), 70)
        add(frame(seen, t, mn, None, lo * a, 0, arrive, f"$\\ell$ = {lo * a:.2f}"), 1300)
    else:
        arrive = (f"Tile {t + 1}'s largest logit, {fmt(Z[t * TILE:(t + 1) * TILE].max())}, is below $m$ = {fmt(mo)}.\n"
                  "The max stays put, so $\\ell$ needs no rescaling.")
        add(frame(seen, t, mn, None, lo, 0, arrive, lbl), 2000)
    grow = (f"Add tile {t + 1}'s four terms $e^{{z - {fmt(mn)}}}$, which sum to {ad:.2f}.\n"
            f"Now $m$ = {fmt(mn)} and $\\ell$ = {ln:.2f}.")
    for f in ease(6):
        add(frame(seen, t, mn, None, lo * a, ad * f, grow, f"$\\ell$ = {lo * a + ad * f:.2f}"), 70)
    durations[-1] = 1700
    seen.append(t)

end = (f"Ordinary softmax gets the same sum, {direct_l:.4f}, with all 16 in memory.\n"
       f"The row's log-sum-exp is $m + \\ln \\ell$ = {fmt(m)} + ln {l:.4f} = {LSE:.4f}.")
final = frame(seen, None, m, None, l, 0, end, f"$\\ell$ = {l:.4f}", check=True)
add(final, 4200)

pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
path = OUT / "p5-online-softmax.gif"
pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
final.save(OUT / "p5-online-softmax-final.webp", lossless=True, method=6)
print(len(frames), "frames", path.stat().st_size // 1024, "KiB", "lse", LSE, "l", l)


# ---- Measured kernel times per step, one stacked bar per version -----------------------------
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from mlstyle import figsize  # noqa: E402

from style import ATTENTION, MATMUL, MEMORY, save  # noqa: E402

KIND = {"matmul": MATMUL, "memory": MEMORY, "attention": ATTENTION}
KEY_NAME = {"matmul": "Matrix multiply", "memory": "Elementwise or reduction", "attention": "Attention"}


def kernel_bars(panels, title, xmax, name, height, step):
    """panels: [(heading, [(row label, total ms from the repo, [(ms, kind), ...]), ...]), ...].
    Segments are kernels in launch order. Labels go inside segments wide enough to hold them."""
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=figsize("blog", aspect=height),
                             constrained_layout=True)
    kinds = []
    for ax, (heading, rows) in zip(axes, panels):
        for yi, (label, total, segs) in enumerate(rows):
            y = len(rows) - 1 - yi
            left = 0.0
            for ms_, kind in segs:
                ax.barh(y, ms_, left=left, height=0.62, color=KIND[kind], edgecolor="white", linewidth=0.8)
                if ms_ >= 0.07 * xmax:
                    ax.text(left + ms_ / 2, y, f"{ms_:.1f}", ha="center", va="center", fontsize=7.5,
                            color=INK if kind == "attention" else "white")
                left += ms_
                kinds.append(kind)
            assert abs(left - total) < 0.01, (label, left, total)
            ax.annotate(f"{total:.1f} ms", (left, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(heading, loc="left", fontsize=9, color=INK, pad=4)
    axes[-1].set_xlim(0, xmax)
    axes[-1].set_xticks(np.arange(0, xmax, step))
    axes[-1].set_xlabel("Kernel time per step (ms)")
    key = {KEY_NAME[k]: KIND[k] for k in KIND if k in kinds}
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6) for c in key.values()]
    axes[0].legend(handles, list(key), loc="lower center", bbox_to_anchor=(0.5, 1), ncol=len(key),
                   bbox_transform=axes[0].transAxes + ScaledTranslation(0, 24 / 72, fig.dpi_scale_trans),
                   frameon=False, borderaxespad=0, borderpad=0, handletextpad=0.15, columnspacing=1.4,
                   fontsize=9, labelcolor=INK)
    ms.fig_titles(fig, title)
    save(fig, name)
    plt.close(fig)


def loss_figure():
    # Jobs 96 and 99 (results/onepass_ce.md), job 183 (head_loss.md), jobs 183 and 188 (head_bwd.md).
    # Kernels under 0.1 ms (casts, label shift, tile join) are kept so the bars sum to the totals.
    kernel_bars([
        ("Loss backward, written by hand", [
            ("Compiled", 18.793, [(5.650, "memory"), (0.076, "memory"), (4.134, "memory"), (8.933, "memory")]),
            ("Custom", 4.413, [(4.413, "memory")]),
        ]),
        ("Head and loss forward, loss in the matmul", [
            ("Compiled", 6.832, [(0.074, "memory"), (4.649, "matmul"), (2.075, "memory"), (0.034, "memory")]),
            ("Custom", 3.849, [(0.074, "memory"), (3.720, "matmul"), (0.055, "memory")]),
        ]),
        ("Head and loss backward, gradient rebuilt in the matmuls", [
            ("Compiled", 11.069, [(4.562, "memory"), (3.332, "matmul"), (3.138, "matmul"), (0.037, "memory")]),
            ("Custom", 7.751, [(3.941, "matmul"), (3.733, "matmul"), (0.077, "memory")]),
        ]),
    ], "Each change to the loss removed a kernel", 22.5, "p5-loss-kernels", 1.05, 5)


def attention_figure():
    # Job 189, results/adopt_fused_attention.md. Before is the library attention with the separate
    # rotary and norm kernels, after is the fused kernels.
    kernel_bars([
        ("Forward", [
            ("Separate", 20.539, [(9.867, "memory"), (10.672, "attention")]),
            ("Fused", 17.479, [(17.479, "attention")]),
        ]),
        ("Backward", [
            ("Separate", 65.748, [(10.665, "attention"), (27.667, "attention"), (7.946, "attention"),
                                  (19.470, "memory")]),
            ("Fused", 38.305, [(18.005, "attention"), (20.300, "attention")]),
        ]),
    ], "Six kernels in 86.3 ms became three in 55.8 ms", 76, "p5-attention-kernels", 0.78, 10)


loss_figure()
attention_figure()
