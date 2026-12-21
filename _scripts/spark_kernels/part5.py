"""Figures for Part 5, Online Softmax for Cross-Entropy and Attention.

The GIF uses a made-up row of 16 logits in 4 tiles. Nothing in it is measured.
Figures 2 to 6 are drawn in architecture.html.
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
