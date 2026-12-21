"""Figures for Part 3, Epilogue Fusion.

p3-epilogue.gif: one program of the fused gate and up kernel (training/fast_ops.py,
`_gate_up_tiles` and `_gated_fwd_kernel` at commit 27cfa80). The 16 steps of the K loop are
real (K = 512, BK = 32). Tile sizes on screen are illustrative.

p3-epilogue-bwd.gif: one program of the fused backward kernel (`_gated_bwd_kernel`), same rules.

p3-bytes: reads and writes of the 65,536 x 1,792 bf16 intermediates (g, u, h, dh, dg, du)
per MLP layer, calculated. Weights and x are not counted.

Figures 2 and 7 to 10 are drawn in architecture.html.
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import figsize
from mlstyle import mpl as ms

from style import (AFTER, BEFORE, INK, LINE, MATMUL, MEMORY, OUT, arrow, box, canvas, dots, grab, label, mix, names,
                   note, panel, save, save_gif)

K_STEPS = 512 // 32
FADED = mix(INK, 0.35)
THIN = 0.5             # lines between the tiles of one matrix
REMOVED = dict(fc="white", ec="#8a9099", lw=LINE, ls=(0, (3, 2)))


def strip(ax, x0, y0, w, h, n, horizontal, step):
    """A strip of n chunks along K, chunk `step` (1-based) current, earlier ones done."""
    for i in range(n):
        r = (x0 + i * w / n, y0, w / n, h) if horizontal else (x0, y0 + h - (i + 1) * h / n, w, h / n)
        fc = "white" if not step or i + 1 > step else MATMUL if i + 1 == step else mix(MATMUL, 0.35)
        box(ax, *r, fc=fc, lw=THIN)
    box(ax, x0, y0, w, h, fc="none")


def tile(ax, x0, y0, w, h, t, name, size=12):
    box(ax, x0, y0, w, h, fc=mix(MATMUL, t))
    if name:
        label(ax, x0 + w / 2, y0 + h / 2, name, size)


# ---- Figure 1: GIF of a plain matrix multiply, one program and its tile ----------------------
def matmul_frame(phase, step=0):
    """C is 4 x 5 tiles and K has 8 steps, both illustrative. Tiles and slices keep their real proportions."""
    n, u = 8, 4                                # steps along K, axes units per 64 rows or columns
    ax0, cx0, y0, by0 = 3, 33, 5.5, 42         # left of A, left of C and B, bottom of A and C, bottom of B
    row, col = 1, 2                            # the tile this program owns, row counted from the top
    ty, tx = y0 + (3 - row) * 2 * u, cx0 + col * u
    fig, ax = canvas(70, "A matrix multiply builds\nits output tile by tile", {
        "start": "C is split into tiles. One program computes the outlined one.",
        "loop": f"Step {step} of {n} along K: multiply two slices, add to the sum",
        "epilogue": "Epilogue: round the finished sum to bf16, still in registers",
        "write": "Write the finished tile to memory",
        "all": "The other programs fill in the other tiles the same way",
    }[phase])

    def shade(mine, k):
        return MATMUL if mine and k + 1 == step else mix(MATMUL, 0.35) if mine and k + 1 < step else "white"

    for r in range(4):
        for k in range(n):
            box(ax, ax0 + k * 3, y0 + (3 - r) * 2 * u, 3, 2 * u, shade(r == row and phase == "loop", k), THIN)
    for c in range(5):
        for k in range(n):
            box(ax, cx0 + c * u, by0 + (n - 1 - k) * 3, u, 3, shade(c == col and phase == "loop", k), THIN)
        for r in range(4):
            full = phase == "all" or (phase == "write" and (r, c) == (row, col))
            box(ax, cx0 + c * u, y0 + (3 - r) * 2 * u, u, 2 * u, MATMUL if full else "white", THIN)
    for x, y, w, h in ((ax0, y0, 3 * n, 8 * u), (cx0, by0, 5 * u, 3 * n), (cx0, y0, 5 * u, 8 * u),
                       (ax0, ty, 3 * n, 2 * u), (tx, by0, u, 3 * n), (tx, ty, u, 2 * u)):
        box(ax, x, y, w, h, "none", 1.4)
    label(ax, ax0 + 1.5 * n, y0 + 8 * u + 1, "$A$", 14, va="bottom")
    label(ax, cx0 - 2, by0 + 1.5 * n, "$B$", 14, ha="right")
    label(ax, cx0 + 2.5 * u, y0 - 1, "$C$", 14, va="top")
    label(ax, ax0 + 1.5 * n - 2, y0 - 1, "$K$", 12, va="top")
    arrow(ax, (ax0 + 1.5 * n + 1, y0 - 3.2), (ax0 + 1.5 * n + 7, y0 - 3.2))

    # The program's registers, at twice the scale of the matrices.
    panel(ax, 62, 5.5, 36, 60.5)
    label(ax, 80, 64, "Registers of\none program", va="top")
    live = phase == "loop"
    ec = tc = INK if live else FADED
    box(ax, 68, 38, 4, 16, MATMUL if live else "white", ec=ec)
    label(ax, 76.5, 46, "×", 14, color=tc)
    box(ax, 81, 44, 8, 4, MATMUL if live else "white", ec=ec)
    label(ax, 70, 36.7, "128 × 32", 10, va="top", color=tc)
    label(ax, 86.5, 42.7, "32 × 64", 10, va="top", color=tc)
    if live:
        arrow(ax, (78.5, 36.5), (78.5, 28))
        label(ax, 80.5, 32.5, "add", ha="left")
    done = step / n if live else 0 if phase == "start" else 1
    tile(ax, 74.5, 10, 8, 16, 0 if phase == "all" else done, "")
    label(ax, 84.3, 18, {"start": "sum = 0", "loop": "running\nsum,\nfloat32", "all": "next\ntile"}.get(
        phase, "finished\ntile,\nbf16"), 10.5, ha="left")
    if phase == "write":
        arrow(ax, (74, 18), (tx + u + 0.8, ty + u), 1.6)
    return grab(fig)


steps = range(1, 9)
matmul_frames = ([matmul_frame("start")] + [matmul_frame("loop", k) for k in steps]
                 + [matmul_frame(p) for p in ("epilogue", "write", "all")])
save_gif(matmul_frames, [2200] + [500] * 7 + [900, 2200, 2000, 2600], "p3-matmul")


# ---- Figure 3: GIF of one output tile through the K loop and the epilogue ------------------
GX, HX, UX, TW = 43, 57, 71, 8       # gate tile, h tile, up tile x positions, tile width
TY, TH = 22, 10                      # tile row y and height
SY, SH = 38, 24                      # weight strips y and height


def frame(phase, step=0):
    fig, ax = canvas(69, "The SiLU gate runs on the tile\nbefore it is written", {
        "start": "One program computes a 128 × 64 tile of $g$ and of $u$",
        "loop": f"K loop, step {step} of {K_STEPS}: add 32 more columns of $x$ to both",
        "epilogue": "Epilogue: compute $h$ = silu($g$) · $u$ in registers",
        "write": "Write $h$, and $g$ and $u$ for the backward pass",
    }[phase])
    done = step / K_STEPS if phase == "loop" else (0 if phase == "start" else 1)
    cur = step if phase == "loop" else 0

    # Registers of one program.
    panel(ax, GX - 3, TY - 3.5, UX + TW - GX + 6, TH + 7)
    label(ax, UX + TW + 4.2, TY + TH / 2, "Registers", ha="left")

    # Inputs: x rows across K, weight columns down K.
    strip(ax, 4, TY, 30, TH, K_STEPS, True, cur)
    label(ax, 19, TY + TH + 1.3, "$x$", 14, va="bottom")
    strip(ax, GX, SY, TW, SH, K_STEPS, False, cur)
    strip(ax, UX, SY, TW, SH, K_STEPS, False, cur)
    label(ax, GX + TW / 2, SY + SH + 0.8, r"$W_{\mathrm{gate}}$", 14, va="bottom")
    label(ax, UX + TW / 2, SY + SH + 0.8, r"$W_{\mathrm{up}}$", 14, va="bottom")

    tile(ax, GX, TY, TW, TH, done, "$g$", 14)
    tile(ax, UX, TY, TW, TH, done, "$u$", 14)
    if phase in ("epilogue", "write"):
        tile(ax, HX, TY, TW, TH, 1.0, "$h$", 14)
        arrow(ax, (GX + TW + 0.4, TY + TH / 2), (HX - 0.5, TY + TH / 2))
        arrow(ax, (UX - 0.4, TY + TH / 2), (HX + TW + 0.5, TY + TH / 2))

    # Memory.
    panel(ax, 1, 1, 98, 11, "white")
    label(ax, 4, 6.5, "Memory", ha="left")
    if phase == "write":
        for x, name in ((GX, "$g$"), (HX, "$h$"), (UX, "$u$")):
            arrow(ax, (x + TW / 2, TY - 0.4), (x + TW / 2, 10.4), 1.6)
            box(ax, x, 3, TW, 7, MATMUL)
            label(ax, x + TW / 2, 6.5, name, 14)
        label(ax, UX + TW + 2, 6.5, "16 KiB\neach", 10.5, ha="left")
    return grab(fig)


frames = ([frame("start")] + [frame("loop", k) for k in range(1, K_STEPS + 1)] + [frame("epilogue"), frame("write")])
save_gif(frames, [1800] + [230] * (K_STEPS - 1) + [700, 1800, 2600], "p3-epilogue")


# ---- Figure 4: GIF of one output tile through the fused backward kernel ----------------------
def backward_frame(phase, step=0):
    """`_gated_bwd_kernel`: tiles are 64 x 128 and K = 512 in steps of 64, so 8 steps. K is drawn compressed."""
    n, tw, th, k = 8, 13, 7, 2.8                       # K steps, tile width and height, one K step
    ya, yb, yc = 47, 25.5, 4                           # bottoms of the loop, epilogue and write rows
    m1, m2, r1, r2 = 5, 28, 62, 82                     # tile columns in memory and in registers
    fig, ax = canvas(85, "The backward kernel\nreads g and u, never dh", {
        "start": r"One program computes a 64 × 128 tile of $\mathrm{d}g$ and of $\mathrm{d}u$",
        "loop": rf"K loop, step {step} of {n}: read two slices, add to $\mathrm{{d}}h$",
        "load": r"Epilogue: read the matching tiles of $g$ and $u$",
        "compute": r"Epilogue: compute $\mathrm{d}g$ and $\mathrm{d}u$ in registers",
        "write": r"Write $\mathrm{d}g$ and $\mathrm{d}u$. The $\mathrm{d}h$ tile is dropped",
    }[phase])
    panel(ax, 1, 1, 44, 83, "white")
    panel(ax, 58, 1, 41, 83)
    label(ax, 3.5, 82, "Memory", va="top", ha="left")
    label(ax, 60.5, 82, "Registers of\none program", va="top", ha="left")

    def empty(x, y, name):
        box(ax, x, y, tw, th, **REMOVED)
        label(ax, x + tw / 2, y + th / 2, name, 13, color="#5f6670")

    def transfer(y, text, right):
        arrow(ax, *(((45.8, y), (57.3, y)) if right else ((57.3, y), (45.8, y))), 1.6)
        label(ax, 51.5, y + 2, text, va="bottom")

    # Row 1, the K loop.
    cur = step if phase == "loop" else 0
    yd = ya + n * k / 2 - th / 2
    strip(ax, 3.5, yd, n * k - 1, th, n, True, cur)
    label(ax, 3.5 + (n * k - 1) / 2, yd + th + 1, r"$\mathrm{d}y$", 13, va="bottom")
    strip(ax, m2, ya, tw, n * k, n, False, cur)
    label(ax, m2 + tw / 2, ya + n * k + 0.6, r"$W_{\mathrm{down}}^{\top}$", 13, va="bottom")
    done = 0 if phase == "start" else step / n if phase == "loop" else 1
    if phase == "write":
        empty(72, yd, r"$\mathrm{d}h$")
        label(ax, 72 + tw / 2, yd - 1.4, "never written", va="top")
    else:
        tile(ax, 72, yd, tw, th, done, r"$\mathrm{d}h$", 13)
    if phase == "loop":
        transfer(yd + th / 2, "read", True)

    # Row 2, the forward pass's g and u.
    for x, name in ((m1, "$g$"), (m2, "$u$")):
        tile(ax, x, yb, tw, th, 1.0, name, 13)
    label(ax, (m1 + m2 + tw) / 2, yb + th + 1.2, "saved by the forward pass", 10, va="bottom")
    if phase in ("load", "compute"):
        for x, name in ((r1, "$g$"), (r2, "$u$")):
            tile(ax, x, yb, tw, th, 1.0, name, 13)
    if phase == "load":
        transfer(yb + th / 2, "read", True)

    # Row 3, the results.
    dg, du = r"$\mathrm{d}g$", r"$\mathrm{d}u$"
    for x, name in ((m1, dg), (m2, du)):
        tile(ax, x, yc, tw, th, 1.0, name, 13) if phase == "write" else empty(x, yc, name)
    if phase in ("compute", "write"):
        for x, name in ((r1, dg), (r2, du)):
            tile(ax, x, yc, tw, th, 1.0, name, 13)
    if phase == "compute":
        label(ax, 78.5, 20.8, r"$\mathrm{d}g = \mathrm{d}h \odot u \odot \mathrm{silu}'(g)$", 10.5)
        label(ax, 78.5, 15.3, r"$\mathrm{d}u = \mathrm{d}h \odot \mathrm{silu}(g)$", 10.5)
    if phase == "write":
        transfer(yc + th / 2, "write", False)
    return grab(fig)


bwd = ([backward_frame("start")] + [backward_frame("loop", k) for k in range(1, 9)]
       + [backward_frame(p) for p in ("load", "compute", "write")])
save_gif(bwd, [2200] + [500] * 7 + [900, 2200, 2600, 3000], "p3-epilogue-bwd")


# ---- Figure 5: each read and write of a 224 MiB tensor per MLP layer (calculated) ------------
T = 65536 * 1792 * 2 / 2**20      # MiB per (65,536 x 1,792) bf16 tensor = 224
assert T == 224


def bytes_figure():
    g, u, h, dh, dg, du = "$g$", "$u$", "$h$", r"$\mathrm{d}h$", r"$\mathrm{d}g$", r"$\mathrm{d}u$"
    fwd = [("write", g), ("write", u), ("read", g), ("read", u), ("write", h)]
    bwd = [("write", dh), ("read", dh), ("read", g), ("read", u), ("write", dg), ("write", du)]
    groups = [  # (pass, transfers with separate kernels, indices the fused kernel keeps)
        ("Forward, training", fwd, {0, 1, 4}),
        ("Forward, evaluation", fwd, {4}),
        ("Backward", bwd, {2, 3, 4, 5}),
    ]
    x0, w, bh = 18, 11.4, 10.4
    fig, ax = canvas(104, "Fusing the gate removes\nthese reads and writes", "1 block = 224 MiB")
    for x, style, text in ((8, dict(fc=mix(MEMORY, 0.4)), "Read"), (30, dict(fc=MEMORY), "Write"),
                           (53, REMOVED, "Removed by fusing")):
        box(ax, x, 98, 4.4, 4.4, **style)
        label(ax, x + 6.3, 100.2, text, ha="left")
    top = 94
    for name, ops, keep in groups:
        label(ax, 1, top, name, 12, ha="left", va="top", fontweight=600)
        for row, kept in enumerate((set(range(len(ops))), keep)):
            y = top - 16 - row * (bh + 1.4)
            label(ax, x0 - 1.8, y + bh / 2, ("Separate", "Fused")[row], ha="right")
            for i, (op, t) in enumerate(ops):
                style = dict(fc=MEMORY if op == "write" else mix(MEMORY, 0.4)) if i in kept else REMOVED
                box(ax, x0 + i * w + 0.6, y, w - 1.2, bh, **style)
                if i in kept:
                    label(ax, x0 + (i + 0.5) * w, y + bh / 2, f"{op}\n{t}")
            label(ax, 99.5, y + bh / 2, f"{len(kept) * T:,.0f}", 12, ha="right", fontweight=600)
        top -= 32
    label(ax, 99.5, 94, "MiB", 12, ha="right", va="top")
    save(fig, "p3-bytes")
    plt.close(fig)


bytes_figure()


# ---- Figure 6: the gate fusion's result (measured, and a projection) -------------------------
def result_figure():
    """Step and evaluation: job 155 (results/adopt_gated_mlp.md). Full run: README rows 7 and 8,
    calculated from 9,375 steps and 100 evaluations."""
    panels = [
        ("Training step", "ms", 458.45, 417.38, "{:.0f}"),
        ("Evaluation", "seconds", 2.6242, 2.0513, "{:.2f}"),
        ("Full run", "minutes, projected", 74.52, 66.85, "{:.1f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(4.8, 3.7))
    for ax, (name, unit, a, b, fmt) in zip(axes, panels):
        ax.bar([0, 1], [a, b], width=0.8, color=[BEFORE, AFTER])
        for x, v in enumerate((a, b)):
            note(ax, fmt.format(v), (x, v), dy=4, ha="center", va="bottom")
        note(ax, f"−{(1 - b / a) * 100:.0f}%", (1, b / 2), ha="center", fontweight=600, halo=False)
        ms.titles(ax, name, small=True)
        ax.set_xlabel(unit)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.65, 1.65)
        ax.set_ylim(0, a * 1.14)
    ms.fig_titles(fig, "The fused gate speeds up\ntraining and evaluation",
                  key={"Separate kernels": BEFORE, "Fused": AFTER}, mark="bar")
    save(fig, "p3-result")
    plt.close(fig)


result_figure()


# ---- Figure 11: step time saved by the three changes in this post (measured) -----------------
def three_fusions():
    """Paired step-time savings in ms. Gate: job 155 (adopt_gated_mlp.md), one pair.
    Merged QKV: job 163 (adopt_merged_qkv.md), two pairs. Residual and RMSNorm in the down
    projection: jobs 387 and 388 (hill/README.md), one pair per seed."""
    rows = [  # (label, per-pair savings in ms)
        ("SiLU gate in\nthe MLP", [458.45 - 417.38]),
        ("Residual add\nand RMSNorm", [307.53 - 303.84, 307.11 - 305.05]),
        ("Merged query,\nkey and value\n(K loop)", [410.03 - 399.97, 410.75 - 400.22]),
    ]
    bytes_ms = 7168 * 2**20 / 228e9 * 1e3   # Part 3's calculated estimate for the gate, 33 ms

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.86))
    y = np.arange(len(rows))[::-1]
    h = 0.55
    for yi, (_, v) in zip(y, rows):
        m = float(np.mean(v))
        ax.barh(yi, m, height=h, color=AFTER)
        dots(ax, v, [yi] * len(v), INK, scale=0.7)
        note(ax, f"{m:.1f}", (max(m, max(v)), yi), dx=9)
    ax.plot([bytes_ms] * 2, [y[0] - h / 2 - 0.08, y[0] + h / 2 + 0.08], color=INK, lw=1.4, ls=(0, (2.5, 1.5)))
    note(ax, f"Calculated from\nbytes, {bytes_ms:.0f}", (bytes_ms, y[0] - h / 2 - 0.08), dy=-2, ha="center", va="top")
    names(ax, y, [r[0] for r in rows])
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Step time saved (ms)")
    ms.titles(ax, "The gate fusion saved the most by far")
    save(fig, "p3-three-fusions")
    plt.close(fig)


three_fusions()

print("ok", (OUT / "p3-epilogue.gif").stat().st_size)
