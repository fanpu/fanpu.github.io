"""Figures for Part 5, Online Softmax for Cross-Entropy and Attention.

The GIF uses a made-up row of 16 logits in 4 tiles. Nothing in it is measured.
Figures 2 to 6 are drawn in architecture.html.
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import mpl as ms

from style import BEFORE, DASH, INK, OUT, YELLOW, grab, note, save_gif

Z = np.array([0.4, 1.2, -0.3, 0.8, 2.5, 0.1, 1.7, -0.6, 1.1, 2.0, -1.0, 0.6, 0.9, 3.1, 1.5, 2.2])
TILE = 4
NT = len(Z) // TILE
GAP = 0.9
XS = np.array([i + (i // TILE) * GAP for i in range(len(Z))])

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
    return f"{x:.1f}".replace("-", "−")


def frame(seen, current, m_line, m_dashed, old_w, new_w, status, l_text=None, check=False):
    """seen: tiles already folded into (m, l). current: tile being read, or None."""
    fig = plt.figure(figsize=(4.8, 5.7), layout="none")
    ms.fig_titles(fig, "Online softmax reads the row\none tile at a time", status)

    ax = fig.add_axes([0.12, 0.385, 0.70, 0.41])
    for i, (x, z) in enumerate(zip(XS, Z)):
        t = i // TILE
        ax.bar(x, z, width=0.8, color=YELLOW if t == current else BEFORE if t in seen else "white", lw=1.7, zorder=2)
        note(ax, fmt(z), (x, z), 0, 3 if z >= 0 else -3, "center", "bottom" if z >= 0 else "top", 9, zorder=4)
    ax.axhline(0, color=INK, lw=1.2, zorder=3)
    reach = [t for t in seen] + ([current] if current is not None else [])
    if reach:
        ends = [XS[0] - 0.6, XS[(max(reach) + 1) * TILE - 1] + 0.6]
        if m_dashed is not None:
            ax.plot(ends, [m_dashed] * 2, color=INK, lw=1.5, ls=DASH, zorder=3)
        ax.plot(ends, [m_line] * 2, color=INK, lw=2.3, zorder=5)
        note(ax, f"$m$ = {fmt(m_line)}", (1, m_line), 6, xycoords=("axes fraction", "data"))
    ax.set_xlim(XS[0] - 0.9, XS[-1] + 0.9)
    ax.set_ylim(-1.7, 3.75)
    ax.set_xticks([XS[t * TILE:(t + 1) * TILE].mean() for t in range(NT)], [f"Tile {t + 1}" for t in range(NT)])
    ax.grid(False, axis="x")
    ax.set_yticks([-1, 0, 1, 2, 3])
    ax.set_ylabel("Logit $z$")

    bx = fig.add_axes([0.12, 0.105, 0.70, 0.21])
    h = 0.2
    y_run = 0.6 if check else 0.38
    bx.barh(y_run, old_w + new_w, height=h, color=BEFORE, zorder=2)
    if new_w > 0:
        bx.barh(y_run, new_w, height=h, left=old_w, color=YELLOW, zorder=2)
    note(bx, "Running sum $\\ell$", (0, y_run + h / 2), 5, 3, va="bottom")
    if l_text:
        note(bx, l_text, (old_w + new_w, y_run), 6)
    if check:
        bx.barh(0.16, direct_l, height=h, color="white", zorder=2)
        note(bx, "Ordinary softmax, all 16 at once", (0, 0.16 + h / 2), 5, 3, va="bottom")
        note(bx, f"{direct_l:.4f}", (direct_l, 0.16), 6)
    bx.set_xlim(0, 5)
    bx.set_ylim(0, 1)
    bx.set_yticks([])
    bx.set_xlabel("Sum of $e^{z - m}$ over the logits read so far")
    return grab(fig)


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
        arrive = (f"Tile {t + 1} raises the max from {fmt(mo)} to {fmt(mn)}, so $\\ell$\n"
                  f"is multiplied by $e^{{{fmt(mo)} - {fmt(mn)}}}$ = {a:.3f}.")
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

end = (f"Ordinary softmax gets the same sum, {direct_l:.4f}.\n"
       f"Log-sum-exp is $m + \\ln \\ell$ = {fmt(m)} + ln {l:.4f} = {LSE:.4f}.")
final = frame(seen, None, m, None, l, 0, end, f"$\\ell$ = {l:.4f}", check=True)
add(final, 4200)

save_gif(frames, durations, "p5-online-softmax")
final.save(OUT / "p5-online-softmax-final.webp", lossless=True, method=6)
print(len(frames), "frames", (OUT / "p5-online-softmax.gif").stat().st_size // 1024, "KiB", "lse", LSE, "l", l)
